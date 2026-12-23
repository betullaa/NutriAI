import 'meal_entry.dart';
import 'nutrition_models.dart';

final class NutrientTotal {
  const NutrientTotal._(this.total, this.knownCount, this.missingCount);

  final double? total;
  final int knownCount;
  final int missingCount;

  bool get isComplete => knownCount > 0 && missingCount == 0;
  bool get isPartial => knownCount > 0 && missingCount > 0;
}

final class DailyIntakeSummary {
  factory DailyIntakeSummary.fromMeals(
    String consumedOnLocal,
    Iterable<MealEntry> meals,
  ) {
    if (!MealEntry.isValidConsumedOnLocal(consumedOnLocal)) {
      throw const FormatException('Geçersiz tüketim günü.');
    }
    final ids = <String>{};
    final values = <NutritionValues>[];
    for (final meal in meals) {
      if (meal.consumedOnLocal != consumedOnLocal) continue;
      if (!ids.add(meal.entryId)) {
        throw const FormatException('Günlük özette yinelenen öğün kaydı.');
      }
      values.add(meal.nutrients);
    }
    return DailyIntakeSummary._(
      consumedOnLocal: consumedOnLocal,
      mealCount: values.length,
      energy: _sum(values, (value) => value.energyKcal),
      protein: _sum(values, (value) => value.proteinG),
      totalCarbohydrate: _sum(values, (value) => value.carbsTotalG),
      availableCarbohydrate: _sum(values, (value) => value.carbsAvailableG),
      fat: _sum(values, (value) => value.fatG),
      fiber: _sum(values, (value) => value.fiberG),
    );
  }

  const DailyIntakeSummary._({
    required this.consumedOnLocal,
    required this.mealCount,
    required this.energy,
    required this.protein,
    required this.totalCarbohydrate,
    required this.availableCarbohydrate,
    required this.fat,
    required this.fiber,
  });

  final String consumedOnLocal;
  final int mealCount;
  final NutrientTotal energy;
  final NutrientTotal protein;
  final NutrientTotal totalCarbohydrate;
  final NutrientTotal availableCarbohydrate;
  final NutrientTotal fat;
  final NutrientTotal fiber;

  static NutrientTotal _sum(
    List<NutritionValues> values,
    double? Function(NutritionValues) read,
  ) {
    var total = 0.0;
    var knownCount = 0;
    for (final nutrients in values) {
      final value = read(nutrients);
      if (value == null) continue;
      total += value;
      if (!total.isFinite) {
        throw const FormatException(
          'Günlük besin toplamı sayı sınırını aşıyor.',
        );
      }
      knownCount++;
    }
    return NutrientTotal._(
      knownCount == 0 ? null : total,
      knownCount,
      values.length - knownCount,
    );
  }
}
