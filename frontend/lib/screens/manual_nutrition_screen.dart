import 'dart:math';

import 'package:flutter/material.dart';

import '../app/local_day.dart';
import '../app/nutrition_display.dart';
import '../app/theme.dart';
import '../models/meal_entry.dart';
import '../services/meal_repository.dart';

class ManualNutritionScreen extends StatefulWidget {
  const ManualNutritionScreen({
    super.key,
    required this.repository,
    required this.now,
    required this.onSaved,
    this.initialFoodName,
  });

  final MealRepository repository;
  final DateTime Function() now;
  final VoidCallback onSaved;
  final String? initialFoodName;

  @override
  State<ManualNutritionScreen> createState() => _ManualNutritionScreenState();
}

class _ManualNutritionScreenState extends State<ManualNutritionScreen> {
  final _form = GlobalKey<FormState>();
  final _name = TextEditingController();
  final _reference = TextEditingController(text: '100');
  final _consumed = TextEditingController();
  final _energy = TextEditingController();
  final _protein = TextEditingController();
  final _carbs = TextEditingController();
  final _fat = TextEditingController();
  final _fiber = TextEditingController();
  ManualAmountUnit _unit = ManualAmountUnit.gram;
  ManualNutrients? _preview;
  bool _saving = false;
  ManualMealEntry? _pending;
  String? _error;
  late DateTime _consumedDay;

  @override
  void initState() {
    super.initState();
    _name.text = widget.initialFoodName ?? '';
    _consumedDay = DateUtils.dateOnly(widget.now().toLocal());
  }

  Future<void> _chooseDay() async {
    final today = DateUtils.dateOnly(widget.now().toLocal());
    final selected = await showDatePicker(
      context: context,
      initialDate: _consumedDay.isAfter(today) ? today : _consumedDay,
      firstDate: DateTime(1),
      lastDate: today,
      currentDate: today,
      helpText: 'Tüketim günü seç',
      cancelText: 'İptal',
      confirmText: 'Seç',
      errorInvalidText: 'Bugün veya geçmiş bir gün seç.',
    );
    if (!mounted || selected == null || selected.isAfter(today)) return;
    setState(() {
      _consumedDay = DateUtils.dateOnly(selected);
      _pending = null;
      _error = null;
    });
  }

  @override
  void dispose() {
    for (final controller in [
      _name,
      _reference,
      _consumed,
      _energy,
      _protein,
      _carbs,
      _fat,
      _fiber,
    ]) {
      controller.dispose();
    }
    super.dispose();
  }

  double? _number(String text) =>
      double.tryParse(text.trim().replaceAll(',', '.'));

  String? _validateNumber(String? text, {bool requiredValue = false}) {
    final input = (text ?? '').trim();
    if (input.isEmpty) return requiredValue ? 'Bu alan gerekli.' : null;
    final value = _number(input);
    if (value == null ||
        !value.isFinite ||
        value < 0 ||
        (requiredValue && (value == 0 || value > 10000))) {
      return requiredValue
          ? '0 ile 10000 arasında pozitif bir değer girin.'
          : 'Geçerli, negatif olmayan bir değer girin.';
    }
    return null;
  }

  void _changed() {
    setState(() {
      _preview = null;
      _pending = null;
      _error = null;
    });
  }

  void _calculate() {
    if (!_form.currentState!.validate()) return;
    try {
      final values = ManualNutrients(
        energyKcal: _number(_energy.text),
        proteinG: _number(_protein.text),
        carbsTotalG: _number(_carbs.text),
        fatG: _number(_fat.text),
        fiberG: _number(_fiber.text),
      );
      final result = values.forAmount(
        referenceAmount: _number(_reference.text)!,
        referenceUnit: _unit,
        consumedAmount: _number(_consumed.text)!,
        consumedUnit: _unit,
      );
      setState(() {
        _preview = result;
        _pending = null;
        _error = null;
      });
    } on FormatException {
      setState(
        () => _error = 'Değerler hesaplanamadı. Girdileri kontrol edin.',
      );
    }
  }

  Future<void> _confirm() async {
    if (_saving || _preview == null) return;
    final repository = widget.repository;
    if (repository is! MixedMealRepository) {
      setState(() => _error = 'Manuel öğün deposuna erişilemiyor.');
      return;
    }
    if (_consumedDay.isAfter(DateUtils.dateOnly(widget.now().toLocal()))) {
      setState(() => _error = 'Bugün veya geçmiş bir gün seçin.');
      return;
    }
    setState(() => _saving = true);
    final accepted = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Manuel öğünü kaydet'),
        content: Text(
          'Tüketim tarihi: ${turkishDay(localDayKey(_consumedDay))}\n\n'
          'Girdiğiniz değerler doğrulanmış katalog verisi değildir. Bu öğün yerel geçmişinize kaydedilsin mi?',
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('Vazgeç'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('Onayla ve kaydet'),
          ),
        ],
      ),
    );
    if (!mounted) return;
    if (accepted != true) {
      setState(() => _saving = false);
      return;
    }
    try {
      final now = widget.now();
      final random = Random.secure();
      final entry = _pending ??= ManualMealEntry(
        entryId: List.generate(
          16,
          (_) => random.nextInt(256).toRadixString(16).padLeft(2, '0'),
        ).join(),
        productName: _name.text.trim(),
        amount: _number(_consumed.text)!,
        amountUnit: _unit,
        nutrients: _preview!,
        recordedAtUtc: now.toUtc(),
        consumedOnLocal: localDayKey(_consumedDay),
        confirmed: true,
      );
      await repository.saveRecord(entry);
      widget.onSaved();
      if (!mounted) return;
      Navigator.pop(context, true);
    } catch (_) {
      if (mounted) {
        setState(() => _error = 'Öğün kaydedilemedi. Lütfen tekrar deneyin.');
      }
    } finally {
      if (mounted) setState(() => _saving = false);
    }
  }

  Widget _field(
    TextEditingController controller,
    String label, {
    bool requiredValue = false,
  }) => Padding(
    padding: const EdgeInsets.only(bottom: NutriSpacing.md),
    child: TextFormField(
      controller: controller,
      enabled: !_saving,
      keyboardType: const TextInputType.numberWithOptions(decimal: true),
      decoration: InputDecoration(labelText: label),
      validator: (value) =>
          _validateNumber(value, requiredValue: requiredValue),
      onChanged: (_) => _changed(),
    ),
  );

  @override
  Widget build(BuildContext context) {
    final unit = switch (_unit) {
      ManualAmountUnit.gram => 'g',
      ManualAmountUnit.milliliter => 'ml',
      ManualAmountUnit.portion => 'porsiyon',
    };
    final preview = _preview;
    return Scaffold(
      appBar: AppBar(title: const Text('Manuel besin girişi', maxLines: 2)),
      body: SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 768),
            child: Form(
              key: _form,
              child: ListView(
                padding: const EdgeInsets.all(NutriSpacing.md),
                children: [
                  Card(
                    child: Padding(
                      padding: const EdgeInsets.all(NutriSpacing.md),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          TextFormField(
                            controller: _name,
                            enabled: !_saving,
                            maxLength: 200,
                            decoration: const InputDecoration(
                              labelText: 'Yemek veya ürün adı',
                            ),
                            validator: (value) => (value ?? '').trim().isEmpty
                                ? 'Ürün adı gerekli.'
                                : null,
                            onChanged: (_) => _changed(),
                          ),
                          DropdownButtonFormField<ManualAmountUnit>(
                            initialValue: _unit,
                            isExpanded: true,
                            decoration: const InputDecoration(
                              labelText: 'Referans birimi',
                            ),
                            items: const [
                              DropdownMenuItem(
                                value: ManualAmountUnit.gram,
                                child: Text('Gram'),
                              ),
                              DropdownMenuItem(
                                value: ManualAmountUnit.milliliter,
                                child: Text('Mililitre'),
                              ),
                              DropdownMenuItem(
                                value: ManualAmountUnit.portion,
                                child: Text('Porsiyon'),
                              ),
                            ],
                            onChanged: _saving
                                ? null
                                : (value) {
                                    if (value != null) {
                                      _unit = value;
                                      _changed();
                                    }
                                  },
                          ),
                          const SizedBox(height: NutriSpacing.md),
                          _field(
                            _reference,
                            'Referans miktarı ($unit)',
                            requiredValue: true,
                          ),
                          _field(_energy, 'Enerji (kcal)'),
                          _field(_protein, 'Protein (g)'),
                          _field(_carbs, 'Toplam karbonhidrat (g)'),
                          _field(_fat, 'Yağ (g)'),
                          _field(_fiber, 'Lif (g)'),
                          _field(
                            _consumed,
                            'Tüketilen miktar ($unit)',
                            requiredValue: true,
                          ),
                          OutlinedButton.icon(
                            onPressed: _saving ? null : _chooseDay,
                            icon: const Icon(Icons.calendar_today_outlined),
                            label: Text(
                              'Tüketim tarihi: ${turkishDay(localDayKey(_consumedDay))}',
                            ),
                          ),
                          const SizedBox(height: NutriSpacing.md),
                          FilledButton(
                            onPressed: _saving ? null : _calculate,
                            child: const Text('Tüketimi hesapla'),
                          ),
                        ],
                      ),
                    ),
                  ),
                  if (preview != null)
                    Card(
                      child: Padding(
                        padding: const EdgeInsets.all(NutriSpacing.md),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: [
                            Text(
                              'Tüketim önizlemesi',
                              style: Theme.of(context).textTheme.titleLarge,
                            ),
                            const Text('Kullanıcı tarafından girildi'),
                            for (final (label, value, unit) in [
                              ('Enerji', preview.energyKcal, 'kcal'),
                              ('Protein', preview.proteinG, 'g'),
                              ('Toplam karbonhidrat', preview.carbsTotalG, 'g'),
                              ('Yağ', preview.fatG, 'g'),
                              ('Lif', preview.fiberG, 'g'),
                            ])
                              Text('$label: ${formatNutrient(value, unit)}'),
                            const SizedBox(height: NutriSpacing.md),
                            FilledButton(
                              onPressed: _saving ? null : _confirm,
                              child: const Text('Öğünü kaydet'),
                            ),
                          ],
                        ),
                      ),
                    ),
                  if (_error != null)
                    Semantics(
                      liveRegion: true,
                      child: Text(
                        _error!,
                        style: TextStyle(
                          color: Theme.of(context).colorScheme.error,
                        ),
                      ),
                    ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}
