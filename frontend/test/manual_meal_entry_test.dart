import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:nutri_ai/models/meal_entry.dart';

void main() {
  test('aynı birimle porsiyon hesabı null ve sıfırı korur', () {
    final values = ManualNutrients(energyKcal: 80, fatG: 0, carbsAvailableG: 4);
    for (final unit in ManualAmountUnit.values) {
      final result = values.forAmount(
        referenceAmount: 100,
        referenceUnit: unit,
        consumedAmount: 150,
        consumedUnit: unit,
      );
      expect(result.energyKcal, 120);
      expect(result.fatG, 0);
      expect(result.carbsAvailableG, 6);
      expect(result.carbsTotalG, isNull);
    }
    expect(
      () => values.forAmount(
        referenceAmount: 100,
        referenceUnit: ManualAmountUnit.gram,
        consumedAmount: 100,
        consumedUnit: ManualAmountUnit.milliliter,
      ),
      throwsFormatException,
    );
  });

  for (final unit in ManualAmountUnit.values) {
    test('manuel $unit kaydı JSON dönüşümü ve null ile sıfır', () {
      final entry = ManualMealEntry(
        entryId: 'synthetic_1',
        productName: 'Örnek ürün',
        amount: 125.5,
        amountUnit: unit,
        nutrients: ManualNutrients(energyKcal: 0, carbsAvailableG: 4.5),
        recordedAtUtc: DateTime.utc(2026, 12, 1),
        consumedOnLocal: '2026-12-01',
        confirmed: true,
      );
      final restored = ManualMealEntry.fromJson(
        jsonDecode(jsonEncode(entry.toJson())),
      );
      expect(restored.sourceType, MealSourceType.userEntered);
      expect(restored.amountUnit, unit);
      expect(restored.amount, 125.5);
      expect(restored.nutrients.energyKcal, 0);
      expect(restored.nutrients.proteinG, isNull);
      expect(restored.nutrients.carbsTotalG, isNull);
      expect(restored.nutrients.carbsAvailableG, 4.5);
      expect(restored.toJson(), entry.toJson());
    });
  }

  test('onaysız veya geçersiz veriler reddedilir', () {
    expect(() => ManualNutrients(fiberG: double.nan), throwsFormatException);
    expect(() => ManualNutrients(fatG: -1), throwsFormatException);
    expect(
      () => ManualMealEntry(
        entryId: 'synthetic_2',
        productName: 'Örnek ürün',
        amount: 1,
        amountUnit: ManualAmountUnit.portion,
        nutrients: ManualNutrients(),
        recordedAtUtc: DateTime.utc(2026),
        consumedOnLocal: '2026-01-01',
        confirmed: false,
      ),
      throwsFormatException,
    );
  });
}
