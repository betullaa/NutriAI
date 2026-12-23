import 'package:flutter/material.dart';

import '../app/theme.dart';
import '../models/daily_nutrition_goals.dart';
import 'design_components.dart';

String dailyGoalLabel(DailyNutrient nutrient) => switch (nutrient) {
  DailyNutrient.energy => 'Enerji (kcal)',
  DailyNutrient.protein => 'Protein (g)',
  DailyNutrient.totalCarbohydrate => 'Toplam karbonhidrat (g)',
  DailyNutrient.fat => 'Yağ (g)',
  DailyNutrient.fiber => 'Lif (g)',
};

String formatDailyGoal(double value) =>
    value.toString().replaceFirst(RegExp(r'\.0$'), '').replaceAll('.', ',');

class DailyGoalsSummary extends StatelessWidget {
  const DailyGoalsSummary({
    super.key,
    required this.goals,
    this.description,
    this.onEdit,
    this.compact = false,
  });

  final DailyNutritionGoals goals;
  final String? description;
  final VoidCallback? onEdit;
  final bool compact;

  @override
  Widget build(BuildContext context) => Card(
    child: Padding(
      padding: const EdgeInsets.all(NutriSpacing.md),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          NutriSectionHeading(
            'Günlük beslenme hedefleri',
            description: description,
          ),
          const SizedBox(height: NutriSpacing.sm),
          if (compact)
            _buildCompactValues(context)
          else
            for (final nutrient in DailyNutrient.values) _value(nutrient),
          if (onEdit case final edit?)
            Align(
              alignment: AlignmentDirectional.centerStart,
              child: TextButton(
                onPressed: edit,
                child: const Text('Hedefleri düzenle'),
              ),
            ),
        ],
      ),
    ),
  );

  Widget _buildCompactValues(BuildContext context) {
    if (DailyNutrient.values.every(
      (nutrient) => goals.activeValue(nutrient) == null,
    )) {
      return const Text('Henüz günlük hedef belirlenmedi.');
    }
    final scale = MediaQuery.textScalerOf(context).scale(14) / 14;
    return LayoutBuilder(
      builder: (context, constraints) {
        final width = constraints.maxWidth >= 540 * scale
            ? (constraints.maxWidth - NutriSpacing.md) / 2
            : constraints.maxWidth;
        return Wrap(
          spacing: NutriSpacing.md,
          children: [
            for (final nutrient in DailyNutrient.values)
              SizedBox(width: width, child: _value(nutrient)),
          ],
        );
      },
    );
  }

  Widget _value(DailyNutrient nutrient) => Padding(
    padding: const EdgeInsets.symmetric(vertical: NutriSpacing.xs),
    child: Text('${dailyGoalLabel(nutrient)}: ${_valueText(nutrient)}'),
  );

  String _valueText(DailyNutrient nutrient) {
    final target = goals.activeValue(nutrient);
    return target == null ? 'Belirlenmedi' : formatDailyGoal(target);
  }
}
