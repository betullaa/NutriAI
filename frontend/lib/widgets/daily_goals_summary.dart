import 'package:flutter/material.dart';

import '../models/daily_nutrition_goals.dart';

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
  const DailyGoalsSummary({super.key, required this.goals, this.description});

  final DailyNutritionGoals goals;
  final String? description;

  @override
  Widget build(BuildContext context) => Card(
    child: Padding(
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Text(
            'Günlük beslenme hedefleri',
            style: Theme.of(context).textTheme.titleMedium,
          ),
          if (description case final text?) Text(text),
          const SizedBox(height: 8),
          for (final nutrient in DailyNutrient.values)
            Padding(
              padding: const EdgeInsets.symmetric(vertical: 2),
              child: Text(
                '${dailyGoalLabel(nutrient)}: ${_valueText(nutrient)}',
              ),
            ),
        ],
      ),
    ),
  );

  String _valueText(DailyNutrient nutrient) {
    final target = goals.activeValue(nutrient);
    return target == null ? 'Belirlenmedi' : formatDailyGoal(target);
  }
}
