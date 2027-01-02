import 'package:flutter_test/flutter_test.dart';
import 'package:nutri_ai/models/daily_intake_summary.dart';
import 'package:nutri_ai/models/meal_entry.dart';

import 'support/intake_fixture.dart';

void main() {
  const day = '2026-12-21';

  test('manual and catalog values are combined without filling gaps', () {
    final manual = ManualMealEntry(
      entryId: 'manual',
      productName: 'Örnek',
      amount: 200,
      amountUnit: ManualAmountUnit.milliliter,
      nutrients: ManualNutrients(energyKcal: 40, fatG: 0),
      recordedAtUtc: DateTime.utc(2026, 12, 21),
      consumedOnLocal: day,
      confirmed: true,
    );
    final summary = DailyIntakeSummary.fromMeals(day, [
      intakeMeal('catalog'),
      manual,
    ]);
    expect(summary.energy.total, 700.125);
    expect(summary.energy.isComplete, isTrue);
    expect(summary.protein.isPartial, isTrue);
    expect(summary.protein.missingCount, 1);
    expect(summary.fat.total, 0);
    expect(summary.fat.knownCount, 2);
  });

  test('includes the saved portion based on the local day rather than UTC', () {
    final meal = intakeMeal('one');
    expect(meal.recordedAtUtc.day, 22);
    final summary = DailyIntakeSummary.fromMeals(day, [
      meal,
      intakeMeal('other', day: '2026-12-22'),
    ]);
    expect(summary.consumedOnLocal, day);
    expect(summary.mealCount, 1);
    expect(summary.energy.total, 660.125);
    expect(summary.energy.knownCount, 1);
    expect(summary.energy.missingCount, 0);
    expect(summary.energy.isComplete, isTrue);
  });

  test('sums multiple meals without rounding, including real zeros', () {
    final summary = DailyIntakeSummary.fromMeals(day, [
      intakeMeal(
        'a',
        energy: 0.004,
        protein: 1.234567,
        availableCarbohydrate: 0,
      ),
      intakeMeal(
        'b',
        energy: 0.004,
        protein: 2.000001,
        availableCarbohydrate: 0.125,
      ),
    ]);
    expect(summary.mealCount, 2);
    expect(summary.energy.total, 0.008);
    expect(summary.protein.total, closeTo(3.234568, 1e-12));
    expect(summary.totalCarbohydrate.total, 10.25);
    expect(summary.availableCarbohydrate.total, 0.125);
    expect(summary.availableCarbohydrate.isComplete, isTrue);
    expect(summary.fat.total, 0);
    expect(summary.fat.knownCount, 2);
    expect(summary.fiber.total, 0.0002);
  });

  test('partial sum counts both known values and missing values', () {
    final partial = DailyIntakeSummary.fromMeals(day, [
      intakeMeal('a'),
      intakeMeal('b', availableCarbohydrate: 0),
      intakeMeal('c', availableCarbohydrate: 2.375),
    ]).availableCarbohydrate;
    expect(partial.total, 2.375);
    expect(partial.knownCount, 2);
    expect(partial.missingCount, 1);
    expect(partial.isPartial, isTrue);
    expect(partial.isComplete, isFalse);
  });

  test('distinguishes all missing values from an empty day', () {
    final unavailable = DailyIntakeSummary.fromMeals(day, [
      intakeMeal('a'),
      intakeMeal('b'),
    ]).availableCarbohydrate;
    expect(unavailable.total, isNull);
    expect(unavailable.knownCount, 0);
    expect(unavailable.missingCount, 2);
    expect(unavailable.isComplete, isFalse);
    expect(unavailable.isPartial, isFalse);
    final empty = DailyIntakeSummary.fromMeals(day, []);
    expect(empty.mealCount, 0);
    expect(empty.energy.total, isNull);
    expect(empty.energy.knownCount, 0);
    expect(empty.energy.missingCount, 0);
  });

  test('rejects invalid days, duplicate IDs and overflow', () {
    final meal = intakeMeal('duplicate');
    expect(
      () => DailyIntakeSummary.fromMeals('2026-02-30', []),
      throwsFormatException,
    );
    expect(
      () => DailyIntakeSummary.fromMeals(day, [meal, meal]),
      throwsFormatException,
    );
    expect(
      () => DailyIntakeSummary.fromMeals(day, [
        intakeMeal('a', energy: 1e308),
        intakeMeal('b', energy: 1e308),
      ]),
      throwsFormatException,
    );
  });
}
