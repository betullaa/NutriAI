import 'package:flutter/material.dart';

import '../app/local_day.dart';
import '../app/nutrition_display.dart';
import '../app/theme.dart';
import '../models/meal_entry.dart';
import '../services/meal_repository.dart';
import '../widgets/design_components.dart';

enum _HistoryFilter { all, today, date }

enum _HistoryRemoval { entry, all, reset }

typedef _RemovalRequest = ({_HistoryRemoval kind, MealRecord? entry});

String _mealName(MealRecord entry) => switch (entry) {
  MealEntry() => entry.foodNameTr,
  ManualMealEntry() => entry.productName,
  _ => throw StateError('Desteklenmeyen öğün türü.'),
};

String _mealAmount(MealRecord entry) => switch (entry) {
  MealEntry() => formatNutrient(entry.portionG, 'g'),
  ManualMealEntry() => formatNutrient(entry.amount, switch (entry.amountUnit) {
    ManualAmountUnit.gram => 'g',
    ManualAmountUnit.milliliter => 'ml',
    ManualAmountUnit.portion => 'porsiyon',
  }),
  _ => throw StateError('Desteklenmeyen öğün türü.'),
};

class MealHistoryScreen extends StatefulWidget {
  const MealHistoryScreen({super.key, required this.repository});

  final MealRepository repository;

  @override
  State<MealHistoryScreen> createState() => _MealHistoryScreenState();
}

class _MealHistoryScreenState extends State<MealHistoryScreen> {
  _HistoryFilter _filter = _HistoryFilter.all;
  DateTime? _selectedDate;
  int _requestId = 0;
  List<MealRecord>? _entries;
  String? _error;
  bool _canReset = false;
  bool _hasHistory = false;
  bool _confirming = false;
  bool _removing = false;
  _RemovalRequest? _failedRemoval;
  bool get _busy => _confirming || _removing;

  @override
  void initState() {
    super.initState();
    _load();
  }

  @override
  void didUpdateWidget(covariant MealHistoryScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!identical(widget.repository, oldWidget.repository)) {
      _removing = false;
      _load();
    }
  }

  Future<void> _load() async {
    final requestId = ++_requestId;
    final date = switch (_filter) {
      _HistoryFilter.all => null,
      _HistoryFilter.today => DateTime.now(),
      _HistoryFilter.date => _selectedDate,
    };
    setState(() {
      _entries = null;
      _error = null;
      _canReset = false;
      _hasHistory = false;
      _failedRemoval = null;
    });
    try {
      final entries = await (date == null
          ? widget.repository.allMealRecords()
          : widget.repository.mealRecordsForDay(localDayKey(date)));
      if (!mounted || requestId != _requestId) return;
      final hasHistory =
          entries.isNotEmpty ||
          (date != null &&
              (await widget.repository.allMealRecords()).isNotEmpty);
      if (!mounted || requestId != _requestId) return;
      setState(() {
        _entries = entries;
        _hasHistory = hasHistory;
      });
    } on MealStorageException catch (error) {
      if (!mounted || requestId != _requestId) return;
      setState(() {
        _canReset = switch (error.reason) {
          MealStorageError.corruptCollection ||
          MealStorageError.duplicateEntryId ||
          MealStorageError.unsupportedSchema => true,
          _ => false,
        };
        _error = switch (error.reason) {
          MealStorageError.corruptCollection ||
          MealStorageError.duplicateEntryId => 'Beslenme geçmişi kaydı bozuk.',
          MealStorageError.unsupportedSchema =>
            'Beslenme geçmişi kaydının sürümü desteklenmiyor.',
          _ => 'Beslenme geçmişi okunamadı.',
        };
      });
    } catch (_) {
      if (!mounted || requestId != _requestId) return;
      setState(() => _error = 'Beslenme geçmişi okunamadı.');
    }
  }

  Future<void> _confirmRemoval(_RemovalRequest request) async {
    if (_busy) return;
    final repository = widget.repository;
    final title = switch (request.kind) {
      _HistoryRemoval.entry => 'Öğün silinsin mi?',
      _HistoryRemoval.all => 'Tüm geçmiş silinsin mi?',
      _HistoryRemoval.reset => 'Okunamayan geçmiş sıfırlansın mı?',
    };
    final details = switch (request.kind) {
      _HistoryRemoval.entry => [
        _mealName(request.entry!),
        'Porsiyon: ${_mealAmount(request.entry!)}',
        'Tüketim tarihi: ${turkishDay(request.entry!.consumedOnLocal)}',
      ],
      _HistoryRemoval.all => [
        'Seçili tarih filtresinden bağımsız olarak bütün günlerdeki öğün kayıtları silinecek.',
      ],
      _HistoryRemoval.reset => [
        'Okunamayan geçmiş ve bu depodaki bütün öğün kayıtları silinecek.',
      ],
    };
    setState(() => _confirming = true);
    var submitted = false;
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: Text(title),
        scrollable: true,
        insetPadding: const EdgeInsets.symmetric(
          horizontal: NutriSpacing.md,
          vertical: NutriSpacing.lg,
        ),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            for (final detail in details) ...[
              Text(detail),
              const SizedBox(height: NutriSpacing.xs),
            ],
            const SizedBox(height: NutriSpacing.sm),
            const NutriStatusMessage(
              status: NutriStatus.error,
              message: 'Bu işlem geri alınamaz.',
            ),
          ],
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('Vazgeç'),
          ),
          FilledButton(
            style: FilledButton.styleFrom(
              backgroundColor: Theme.of(context).colorScheme.error,
              foregroundColor: Theme.of(context).colorScheme.onError,
            ),
            onPressed: () {
              if (submitted) return;
              submitted = true;
              Navigator.pop(context, true);
            },
            child: Text(
              request.kind == _HistoryRemoval.reset ? 'Sıfırla' : 'Sil',
            ),
          ),
        ],
      ),
    );
    if (!mounted) return;
    setState(() => _confirming = false);
    if (confirmed != true || !identical(repository, widget.repository)) return;

    ++_requestId;
    setState(() {
      _removing = true;
      _failedRemoval = null;
    });
    try {
      if (request.entry case final entry?) {
        await repository.delete(entry.entryId, confirmed: true);
      } else {
        await repository.clear(confirmed: true);
      }
    } catch (_) {
      if (mounted && identical(repository, widget.repository)) {
        setState(() {
          _removing = false;
          _failedRemoval = request;
        });
      }
      return;
    }
    if (!mounted || !identical(repository, widget.repository)) return;
    setState(() {
      _removing = false;
      if (request.kind != _HistoryRemoval.entry) _filter = _HistoryFilter.all;
    });
    await _load();
  }

  void _selectFilter(_HistoryFilter filter) {
    if (filter == _filter) return;
    _filter = filter;
    _load();
  }

  Future<void> _chooseDate() async {
    final today = DateUtils.dateOnly(DateTime.now());
    final previous = _selectedDate;
    final chosen = await showDatePicker(
      context: context,
      firstDate: DateTime(1),
      lastDate: today,
      initialDate: previous != null && !previous.isAfter(today)
          ? previous
          : today,
      helpText: 'Tüketim günü seç',
      cancelText: 'İptal',
      confirmText: 'Seç',
      errorFormatText: 'Geçerli bir tarih girin.',
      errorInvalidText: 'Bugün veya geçmiş bir gün seç.',
    );
    if (!mounted || chosen == null || chosen.isAfter(today)) return;
    _selectedDate = chosen;
    _filter = _HistoryFilter.date;
    _load();
  }

  @override
  Widget build(BuildContext context) {
    final selectedDate = _selectedDate;
    return Scaffold(
      body: SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 800),
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: NutriSpacing.md),
              child: Column(
                children: [
                  const SizedBox(height: NutriSpacing.sm),
                  _buildToolbar(),
                  Expanded(
                    child: CustomScrollView(
                      slivers: [
                        SliverToBoxAdapter(child: _buildHeader(selectedDate)),
                        _buildContent(),
                        SliverToBoxAdapter(child: _buildDataControls()),
                      ],
                    ),
                  ),
                  if (_removing)
                    const Padding(
                      padding: EdgeInsets.symmetric(vertical: NutriSpacing.sm),
                      child: NutriStatusMessage(
                        status: NutriStatus.loading,
                        message: 'Geçmiş güncelleniyor…',
                      ),
                    ),
                  if (_failedRemoval case final request?)
                    _removalError(request),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildToolbar() => Row(
    children: [
      const BackButton(),
      Expanded(
        child: Semantics(
          header: true,
          child: Text(
            'Beslenme geçmişi',
            style: Theme.of(context).textTheme.displaySmall,
          ),
        ),
      ),
      IconButton(
        tooltip: 'Geçmişi yenile',
        onPressed: _busy ? null : _load,
        icon: const Icon(Icons.refresh_rounded),
      ),
    ],
  );

  Widget _buildHeader(DateTime? selectedDate) => Column(
    crossAxisAlignment: CrossAxisAlignment.stretch,
    children: [
      const SizedBox(height: NutriSpacing.sm),
      Wrap(
        spacing: NutriSpacing.sm,
        runSpacing: NutriSpacing.xs,
        children: [
          ChoiceChip(
            label: const Text('Tüm öğünler'),
            selected: _filter == _HistoryFilter.all,
            onSelected: _busy ? null : (_) => _selectFilter(_HistoryFilter.all),
          ),
          ChoiceChip(
            label: const Text('Bugün'),
            selected: _filter == _HistoryFilter.today,
            onSelected: _busy
                ? null
                : (_) => _selectFilter(_HistoryFilter.today),
          ),
          ChoiceChip(
            label: const Text('Tarih seç'),
            selected: _filter == _HistoryFilter.date,
            onSelected: _busy ? null : (_) => _chooseDate(),
          ),
        ],
      ),
      if (_filter == _HistoryFilter.date && selectedDate != null)
        Padding(
          padding: const EdgeInsets.only(top: NutriSpacing.sm),
          child: Text('Seçilen gün: ${turkishDay(localDayKey(selectedDate))}'),
        ),
      const SizedBox(height: NutriSpacing.sm),
    ],
  );

  Widget _buildContent() {
    final error = _error;
    final entries = _entries;
    if (error != null) {
      return _message(
        NutriStatus.error,
        error,
        action: TextButton(
          onPressed: _busy ? null : _load,
          child: const Text('Tekrar dene'),
        ),
      );
    }
    if (entries == null) {
      return _message(NutriStatus.loading, 'Beslenme geçmişi yükleniyor…');
    }
    if (entries.isEmpty) {
      return _message(
        NutriStatus.empty,
        _filter == _HistoryFilter.all
            ? 'Henüz hiçbir öğün kaydedilmedi.'
            : 'Seçilen tarihte öğün bulunamadı.',
      );
    }
    return SliverList.builder(
      itemCount: entries.length,
      itemBuilder: (context, index) {
        final entry = entries[index];
        final startsDay =
            index == 0 ||
            entries[index - 1].consumedOnLocal != entry.consumedOnLocal;
        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            if (startsDay)
              Padding(
                padding: const EdgeInsets.only(top: 12, bottom: 4),
                child: Semantics(
                  header: true,
                  child: Text(
                    turkishDay(entry.consumedOnLocal),
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                ),
              ),
            _MealHistoryCard(
              entry: entry,
              onDelete: _busy
                  ? null
                  : () => _confirmRemoval((
                      kind: _HistoryRemoval.entry,
                      entry: entry,
                    )),
            ),
          ],
        );
      },
    );
  }

  Widget _removalError(_RemovalRequest request) {
    final message = switch (request.kind) {
      _HistoryRemoval.entry => 'Öğün silinemedi.',
      _HistoryRemoval.all => 'Geçmiş silinemedi.',
      _HistoryRemoval.reset => 'Geçmiş sıfırlanamadı.',
    };
    return Wrap(
      crossAxisAlignment: WrapCrossAlignment.center,
      children: [
        Semantics(liveRegion: true, child: Text(message)),
        TextButton(
          onPressed: _busy ? null : () => _confirmRemoval(request),
          child: const Text('Silmeyi tekrar dene'),
        ),
      ],
    );
  }

  Widget _buildDataControls() => Padding(
    padding: const EdgeInsets.symmetric(vertical: NutriSpacing.md),
    child: Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        if (_hasHistory || _canReset)
          OutlinedButton.icon(
            style: OutlinedButton.styleFrom(
              foregroundColor: Theme.of(context).colorScheme.error,
            ),
            onPressed: _busy
                ? null
                : () => _confirmRemoval((
                    kind: _canReset
                        ? _HistoryRemoval.reset
                        : _HistoryRemoval.all,
                    entry: null,
                  )),
            icon: const Icon(Icons.delete_sweep_outlined),
            label: Text(
              _canReset ? 'Okunamayan geçmişi sıfırla' : 'Tüm geçmişi sil',
            ),
          ),
        const SizedBox(height: NutriSpacing.sm),
        Text(
          'Öğünler bu cihazın veya tarayıcının yerel alanında saklanır. '
          'Şifreleme garantisi yoktur. Tarayıcı verileri temizlenirse geçmiş kaybolabilir.',
          style: Theme.of(context).textTheme.bodySmall,
        ),
      ],
    ),
  );

  Widget _message(NutriStatus status, String text, {Widget? action}) =>
      SliverToBoxAdapter(
        child: Card(
          child: Padding(
            padding: const EdgeInsets.all(NutriSpacing.md),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: [
                NutriStatusMessage(status: status, message: text),
                ?action,
              ],
            ),
          ),
        ),
      );
}

class _MealHistoryCard extends StatelessWidget {
  const _MealHistoryCard({required this.entry, required this.onDelete});

  final MealRecord entry;
  final VoidCallback? onDelete;

  @override
  Widget build(BuildContext context) {
    final nutrients = entry.nutrients;
    final catalog = entry is MealEntry ? entry as MealEntry : null;
    final manual = entry is ManualMealEntry ? entry as ManualMealEntry : null;
    final theme = Theme.of(context);
    final category = switch (catalog?.mealCategory ?? manual?.mealCategory) {
      MealCategory.breakfast => const Text('Öğün: Kahvaltı'),
      MealCategory.lunch => const Text('Öğün: Öğle yemeği'),
      MealCategory.dinner => const Text('Öğün: Akşam yemeği'),
      MealCategory.snack => const Text('Öğün: Ara öğün'),
      null => null,
    };
    return Card(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(
          NutriSpacing.md,
          NutriSpacing.sm,
          NutriSpacing.md,
          NutriSpacing.xs,
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Expanded(
                  child: Text(
                    _mealName(entry),
                    style: theme.textTheme.titleLarge,
                  ),
                ),
                IconButton(
                  key: ValueKey('delete-meal-${entry.entryId}'),
                  tooltip: 'Öğünü sil: ${_mealName(entry)}',
                  color: Theme.of(context).colorScheme.error,
                  onPressed: onDelete,
                  icon: const Icon(Icons.delete_outline),
                ),
              ],
            ),
            Text(
              'Porsiyon: ${_mealAmount(entry)}',
              style: theme.textTheme.titleMedium,
            ),
            ?category,
            if (catalog != null)
              Text(
                'Besin profili: ${catalog.profileNameTr}',
                style: theme.textTheme.bodySmall,
              )
            else
              Text(
                'Kullanıcı tarafından girildi',
                style: theme.textTheme.bodySmall,
              ),
            const SizedBox(height: NutriSpacing.sm),
            NutrientValueLine(
              label: 'Enerji',
              value: nutrients.energyKcal,
              unit: 'kcal',
              emphasized: true,
            ),
            LayoutBuilder(
              builder: (context, constraints) {
                final scale = MediaQuery.textScalerOf(context).scale(14) / 14;
                final width = constraints.maxWidth >= 280 * scale
                    ? (constraints.maxWidth - NutriSpacing.sm) / 2
                    : constraints.maxWidth;
                return Wrap(
                  spacing: NutriSpacing.sm,
                  children: [
                    for (final (label, value) in [
                      ('Protein', nutrients.proteinG),
                      ('Toplam karbonhidrat', nutrients.carbsTotalG),
                      ('Yağ', nutrients.fatG),
                      ('Lif', nutrients.fiberG),
                    ])
                      SizedBox(
                        width: width,
                        child: NutrientValueLine(
                          label: label,
                          value: value,
                          unit: 'g',
                        ),
                      ),
                  ],
                );
              },
            ),
            ExpansionTile(
              key: PageStorageKey(entry.entryId),
              tilePadding: EdgeInsets.zero,
              title: const Text('Kaynak ve öğün ayrıntıları'),
              expandedCrossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'Kullanılabilir karbonhidrat: ${formatNutrient(nutrients.carbsAvailableG, 'g')}',
                ),
                if (catalog != null) ...[
                  Text(
                    'Kaynak: ${catalog.source.attribution} (${catalog.source.sourceId})',
                  ),
                  Text(
                    'Kaynak kayıt kimliği: ${catalog.source.sourceRecordId}',
                  ),
                  Text('Kaynak sürümü: ${catalog.source.sourceRelease}'),
                  Text('Katalog sürümü: ${catalog.catalogVersion}'),
                  Text('Hazırlanış: ${catalog.preparation}'),
                  Text(nutritionScopeLabel(catalog.matchScope)),
                  Text('Tahmin notu: ${catalog.estimateNote}'),
                  Text('Sınırlamalar: ${catalog.limitations}'),
                ] else
                  const Text('Kaynak: Kullanıcı tarafından girildi'),
              ],
            ),
          ],
        ),
      ),
    );
  }
}
