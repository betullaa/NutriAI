enum DailyNutrient {
  energy('energy_kcal'),
  protein('protein_g'),
  totalCarbohydrate('total_carbohydrate_g'),
  fat('fat_g'),
  fiber('fiber_g');

  const DailyNutrient(this.jsonKey);

  final String jsonKey;
}

/// Manually entered daily targets, with no inferred values.
final class DailyNutritionGoals {
  static const empty = DailyNutritionGoals._({});

  factory DailyNutritionGoals(Map<DailyNutrient, num?> values) =>
      DailyNutritionGoals._(
        Map.unmodifiable({
          for (final nutrient in DailyNutrient.values)
            nutrient: _validate(values[nutrient]),
        }),
      );

  factory DailyNutritionGoals.fromJson(Object? value) {
    if (value == null) return empty;
    if (value is! Map<String, Object?>) {
      throw const FormatException(
        'Beslenme hedefleri bir JSON nesnesi olmalı.',
      );
    }
    return DailyNutritionGoals._(
      Map.unmodifiable({
        for (final nutrient in DailyNutrient.values)
          nutrient: _validate(value[nutrient.jsonKey]),
      }),
    );
  }

  const DailyNutritionGoals._(this._values);

  final Map<DailyNutrient, double?> _values;

  double? operator [](DailyNutrient nutrient) => _values[nutrient];

  /// Legacy zero values remain in storage but represent an unset target.
  double? activeValue(DailyNutrient nutrient) {
    final value = this[nutrient];
    return value != null && value > 0 ? value : null;
  }

  Map<String, Object?> toJson() => {
    for (final nutrient in DailyNutrient.values)
      nutrient.jsonKey: this[nutrient],
  };

  static double? _validate(Object? value) {
    if (value == null) return null;
    if (value is! num || !value.isFinite || value < 0) {
      throw const FormatException(
        'Beslenme hedefi sonlu, negatif olmayan bir sayı olmalı.',
      );
    }
    return value.toDouble();
  }
}
