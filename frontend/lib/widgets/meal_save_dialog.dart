import 'package:flutter/material.dart';

import '../app/local_day.dart';
import '../app/theme.dart';
import '../models/meal_entry.dart';
import '../models/nutrition_models.dart';

typedef MealSaveSelection = ({String consumedOnLocal, MealCategory? category});

class MealSaveDialog extends StatefulWidget {
  const MealSaveDialog({
    super.key,
    required this.result,
    required this.today,
    required this.portionLabel,
    required this.nutritionValues,
    required this.additionalPortion,
  });

  final NutritionCalculationResult result;
  final DateTime today;
  final String portionLabel;
  final Widget nutritionValues;
  final bool additionalPortion;

  @override
  State<MealSaveDialog> createState() => _MealSaveDialogState();
}

class _MealSaveDialogState extends State<MealSaveDialog> {
  late final DateTime _today = DateUtils.dateOnly(widget.today);
  late DateTime _day = _today;
  MealCategory? _category;
  bool _submitted = false;

  String get _dayKey => localDayKey(_day);

  Future<void> _chooseDay() async {
    final day = await showDatePicker(
      context: context,
      initialDate: _day,
      firstDate: DateTime(1),
      lastDate: _today,
      currentDate: _today,
      helpText: 'Tüketim günü seç',
      cancelText: 'İptal',
      confirmText: 'Seç',
      errorInvalidText: 'Bugün veya geçmiş bir gün seç.',
    );
    if (!mounted || day == null || day.isAfter(_today)) return;
    setState(() => _day = day);
  }

  void _confirm() {
    if (_submitted) return;
    _submitted = true;
    Navigator.pop<MealSaveSelection>(context, (
      consumedOnLocal: _dayKey,
      category: _category,
    ));
  }

  @override
  Widget build(BuildContext context) {
    final result = widget.result;
    final theme = Theme.of(context);
    return AlertDialog(
      insetPadding: const EdgeInsets.symmetric(
        horizontal: NutriSpacing.md,
        vertical: NutriSpacing.lg,
      ),
      constraints: const BoxConstraints(maxWidth: 520),
      title: Text(
        widget.additionalPortion
            ? 'Başka porsiyonu kaydet'
            : 'Öğün kaydını onayla',
      ),
      scrollable: true,
      content: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(
            'Yemek: ${result.foodNameTr}',
            style: theme.textTheme.titleLarge,
          ),
          Text('Besin profili: ${result.profileNameTr}'),
          Text(
            'Porsiyon: ${widget.portionLabel} g',
            style: theme.textTheme.titleMedium,
          ),
          const SizedBox(height: NutriSpacing.md),
          Container(
            padding: const EdgeInsets.all(NutriSpacing.md),
            decoration: BoxDecoration(
              color: NutriColors.surfaceVariant,
              borderRadius: NutriRadius.mdAll,
            ),
            child: widget.nutritionValues,
          ),
          const SizedBox(height: NutriSpacing.md),
          OutlinedButton.icon(
            onPressed: _chooseDay,
            icon: const Icon(Icons.calendar_today_outlined),
            label: Text('Tüketim tarihi: ${turkishDay(_dayKey)}'),
          ),
          const SizedBox(height: NutriSpacing.sm),
          DropdownButtonFormField<MealCategory?>(
            initialValue: null,
            isExpanded: true,
            itemHeight: null,
            decoration: const InputDecoration(labelText: 'Öğün kategorisi'),
            items: const [
              DropdownMenuItem(value: null, child: Text('Belirtilmedi')),
              DropdownMenuItem(
                value: MealCategory.breakfast,
                child: Text('Kahvaltı'),
              ),
              DropdownMenuItem(
                value: MealCategory.lunch,
                child: Text('Öğle yemeği'),
              ),
              DropdownMenuItem(
                value: MealCategory.dinner,
                child: Text('Akşam yemeği'),
              ),
              DropdownMenuItem(
                value: MealCategory.snack,
                child: Text('Ara öğün'),
              ),
            ],
            onChanged: (value) => _category = value,
          ),
        ],
      ),
      actions: [
        TextButton(
          onPressed: () => Navigator.pop(context),
          child: const Text('İptal'),
        ),
        FilledButton(onPressed: _confirm, child: const Text('Kaydet')),
      ],
    );
  }
}
