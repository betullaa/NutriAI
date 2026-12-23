import 'dart:math';

import 'package:flutter/material.dart';

import '../models/daily_nutrition_goals.dart';
import '../models/user_profile.dart';
import '../services/user_profile_repository.dart';
import '../widgets/daily_goals_summary.dart';

class UserProfileScreen extends StatefulWidget {
  const UserProfileScreen({
    super.key,
    required this.repository,
    required this.savedProfile,
    required this.onSavedProfileChanged,
  });

  final UserProfileRepository repository;
  final UserProfile? savedProfile;
  final ValueChanged<UserProfile?> onSavedProfileChanged;

  @override
  State<UserProfileScreen> createState() => _UserProfileScreenState();
}

class _UserProfileScreenState extends State<UserProfileScreen> {
  final _formKey = GlobalKey<FormState>();
  final _displayName = TextEditingController();
  final _goalControllers = {
    for (final nutrient in DailyNutrient.values)
      nutrient: TextEditingController(),
  };
  String? _draftProfileId;
  String? _error;
  String? _notice;
  bool _busy = false;
  bool _editing = false;
  bool _canReset = false;

  @override
  void initState() {
    super.initState();
    _load();
  }

  @override
  void dispose() {
    _displayName.dispose();
    for (final controller in _goalControllers.values) {
      controller.dispose();
    }
    super.dispose();
  }

  Future<void> _load() async {
    if (_busy) return;
    setState(() {
      _busy = true;
      _error = null;
      _notice = null;
      _canReset = false;
    });
    try {
      final profile = await widget.repository.read();
      if (mounted) widget.onSavedProfileChanged(profile);
    } on UserProfileStorageException catch (error) {
      if (!mounted) return;
      setState(() {
        _canReset =
            error.reason == UserProfileStorageError.corruptRecord ||
            error.reason == UserProfileStorageError.unsupportedSchema;
        _error = switch (error.reason) {
          UserProfileStorageError.corruptRecord => 'Profil kaydı bozuk.',
          UserProfileStorageError.unsupportedSchema =>
            'Profil kaydının sürümü desteklenmiyor.',
          _ => 'Profil yüklenemedi. Tekrar deneyebilirsin.',
        };
      });
    } catch (_) {
      if (mounted) {
        setState(() => _error = 'Profil yüklenemedi. Tekrar deneyebilirsin.');
      }
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  void _edit() {
    final profile = widget.savedProfile;
    _displayName.text = profile?.displayName ?? '';
    for (final entry in _goalControllers.entries) {
      final value = profile?.dailyGoals[entry.key];
      entry.value.text = value == null ? '' : formatDailyGoal(value);
    }
    setState(() {
      _editing = true;
      _error = null;
      _notice = null;
    });
  }

  void _closeEditor() {
    _displayName.clear();
    _clearGoalFields();
    _draftProfileId = null;
    _editing = false;
    _error = null;
  }

  Future<void> _save() async {
    if (_busy || !_editing) return;
    if (!_formKey.currentState!.validate()) {
      setState(() => _error = 'İşaretli alanları kontrol et.');
      return;
    }
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final goals = DailyNutritionGoals({
        for (final entry in _goalControllers.entries)
          entry.key: _parseGoal(entry.value.text),
      });
      final profile =
          widget.savedProfile?.copyWith(
            displayName: _displayName.text,
            dailyGoals: goals,
          ) ??
          UserProfile(
            profileId: _draftProfileId ??= _newProfileId(),
            displayName: _displayName.text,
            dailyGoals: goals,
          );
      await widget.repository.save(profile);
      if (!mounted) return;
      widget.onSavedProfileChanged(profile);
      setState(() {
        _closeEditor();
        _notice = 'Profil kaydedildi.';
      });
    } catch (_) {
      if (mounted) {
        setState(() => _error = 'Profil kaydedilemedi. Tekrar deneyebilirsin.');
      }
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  static String _newProfileId() {
    final random = Random.secure();
    return List.generate(
      16,
      (_) => random.nextInt(256).toRadixString(16).padLeft(2, '0'),
    ).join();
  }

  void _clearGoalFields() {
    for (final controller in _goalControllers.values) {
      controller.clear();
    }
  }

  static double? _parseGoal(String input) =>
      double.tryParse(input.trim().replaceAll(',', '.'));

  static const _goalContext =
      'Yalnızca uzmanının belirlediği hedefleri gir. Uygulama hedef önermez.';

  Widget _errorMessage(String message) => Semantics(
    liveRegion: true,
    child: Text(
      message,
      style: TextStyle(color: Theme.of(context).colorScheme.error),
    ),
  );

  Future<void> _confirmDeletion({bool unreadable = false}) async {
    if (_busy) return;
    setState(() => _busy = true);
    try {
      final confirmed = await showDialog<bool>(
        context: context,
        builder: (context) => AlertDialog(
          title: Text(
            unreadable ? 'Profil sıfırlansın mı?' : 'Profil silinsin mi?',
          ),
          content: const Text(
            'Bu cihazdaki profil kaydı kalıcı olarak silinecek. Öğün geçmişi korunur. '
            'Onu kaldırmak için Beslenme geçmişi ekranındaki Tüm geçmişi sil seçeneğini kullanın.',
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(context, false),
              child: const Text('Vazgeç'),
            ),
            FilledButton(
              onPressed: () => Navigator.pop(context, true),
              child: const Text('Kaydı sil'),
            ),
          ],
        ),
      );
      if (!mounted || confirmed != true) return;
      await widget.repository.delete(confirmUnreadable: unreadable);
      if (!mounted) return;
      widget.onSavedProfileChanged(null);
      setState(() {
        _closeEditor();
        _canReset = false;
        _notice = unreadable ? 'Profil kaydı sıfırlandı.' : 'Profil silindi.';
      });
    } catch (_) {
      if (mounted) {
        setState(() {
          _notice = null;
          _error = unreadable
              ? 'Profil sıfırlanamadı. Tekrar deneyebilirsin.'
              : 'Profil silinemedi. Tekrar deneyebilirsin.';
        });
      }
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final error = _error;
    final notice = _notice;
    final profile = widget.savedProfile;
    return SingleChildScrollView(
      padding: const EdgeInsets.all(20),
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 520),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text('Profil', style: theme.textTheme.headlineSmall),
              const SizedBox(height: 16),
              if (_busy) ...[
                LinearProgressIndicator(
                  semanticsLabel: _editing
                      ? 'Profil kaydediliyor'
                      : 'Profil işleniyor',
                ),
                const SizedBox(height: 12),
              ],
              if (error != null && !_editing) ...[
                _errorMessage(error),
                const SizedBox(height: 12),
              ],
              if (notice != null) ...[
                Semantics(liveRegion: true, child: Text(notice)),
                const SizedBox(height: 12),
              ],
              if (_editing)
                _buildEditor()
              else if (!_busy && error != null && profile == null)
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    OutlinedButton(
                      onPressed: _load,
                      child: const Text('Tekrar dene'),
                    ),
                    if (_canReset)
                      FilledButton(
                        onPressed: () => _confirmDeletion(unreadable: true),
                        child: const Text('Profili sıfırla'),
                      ),
                  ],
                )
              else if (!_busy)
                Card(
                  child: Padding(
                    padding: const EdgeInsets.all(16),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          profile == null
                              ? 'Henüz profil oluşturulmadı.'
                              : profile.displayName ?? 'Görünen ad eklenmedi.',
                          style: theme.textTheme.titleMedium,
                        ),
                        const SizedBox(height: 12),
                        FilledButton(
                          onPressed: _edit,
                          child: Text(
                            profile == null ? 'Profil oluştur' : 'Düzenle',
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              if (!_busy && !_editing && profile != null) ...[
                const SizedBox(height: 16),
                DailyGoalsSummary(
                  goals: profile.dailyGoals,
                  description: _goalContext,
                ),
              ],
              if (!_busy && profile != null)
                Align(
                  alignment: Alignment.centerLeft,
                  child: TextButton(
                    onPressed: _confirmDeletion,
                    style: TextButton.styleFrom(
                      foregroundColor: theme.colorScheme.error,
                    ),
                    child: const Text('Profili sil'),
                  ),
                ),
              const SizedBox(height: 16),
              const Text(
                'Profil bu cihazda saklanır. Yerel depolama şifreleme garantisi '
                'vermez. Tarayıcı verilerini temizlersen profilin silinebilir.',
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildEditor() => Form(
    key: _formKey,
    child: Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        TextFormField(
          key: const ValueKey('profile-display-name'),
          controller: _displayName,
          enabled: !_busy,
          decoration: const InputDecoration(
            labelText: 'Görünen ad (isteğe bağlı)',
          ),
          textInputAction: TextInputAction.next,
          validator: (value) =>
              (value ?? '').trim().runes.length >
                  UserProfile.maxDisplayNameLength
              ? 'En fazla ${UserProfile.maxDisplayNameLength} karakter gir.'
              : null,
        ),
        const SizedBox(height: 20),
        Text(
          'Günlük beslenme hedefleri',
          style: Theme.of(context).textTheme.titleMedium,
        ),
        const Text(_goalContext),
        const Text('Boş veya sıfır değerli alanlar etkin hedef sayılmaz.'),
        for (final entry in _goalControllers.entries) ...[
          const SizedBox(height: 8),
          TextFormField(
            key: ValueKey(entry.key),
            controller: entry.value,
            enabled: !_busy,
            decoration: InputDecoration(labelText: dailyGoalLabel(entry.key)),
            keyboardType: const TextInputType.numberWithOptions(decimal: true),
            textInputAction: entry.key == DailyNutrient.fiber
                ? TextInputAction.done
                : TextInputAction.next,
            onFieldSubmitted: entry.key == DailyNutrient.fiber
                ? (_) => _save()
                : null,
            validator: (input) {
              if (input == null || input.trim().isEmpty) return null;
              final value = _parseGoal(input);
              if (value == null || !value.isFinite || value < 0) {
                return 'Sıfır veya pozitif, sonlu bir sayı gir.';
              }
              return null;
            },
          ),
        ],
        Align(
          alignment: Alignment.centerLeft,
          child: TextButton(
            onPressed: _busy ? null : _clearGoalFields,
            child: const Text('Hedef alanlarını temizle'),
          ),
        ),
        if (_error case final message?) _errorMessage(message),
        const SizedBox(height: 12),
        Wrap(
          spacing: 8,
          runSpacing: 8,
          children: [
            FilledButton(
              onPressed: _busy ? null : _save,
              child: const Text('Kaydet'),
            ),
            OutlinedButton(
              onPressed: _busy ? null : () => setState(_closeEditor),
              child: const Text('İptal'),
            ),
          ],
        ),
      ],
    ),
  );
}
