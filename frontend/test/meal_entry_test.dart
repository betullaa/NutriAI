import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:nutri_ai/models/meal_entry.dart';
import 'package:nutri_ai/models/nutrition_models.dart';

typedef Json = Map<String, Object?>;

Json _source() => {
  'source_id': 'synthetic_catalog',
  'source_record_id': 'fixture-01',
  'original_food_description': 'Synthetic baklava',
  'source_release': 'fixture-v1',
  'source_url': 'https://example.invalid/nutrition/fixture',
  'license': 'synthetic-fixture',
  'attribution': 'Sentetik kaynak',
  'method': 'synthetic_test',
  'fndds_food_code': null,
  'fdc_id': null,
};

Json _nutrients() => {
  'energy_kcal': 660,
  'protein_g': 9.87654321,
  'carbs_total_g': 56.325,
  'carbs_available_g': null,
  'fat_g': 0,
  'fiber_g': 3.75,
};

Json _calculation() => {
  'food_id': 'baklava',
  'profile_id': 'baklava_fixture',
  'food_name_tr': 'Baklava',
  'food_name_en': 'Baklava',
  'profile_name_tr': 'Fıstıklı örnek',
  'profile_name_en': 'Pistachio fixture',
  'portion_g': 150,
  'reference_basis_g': 100,
  'catalog_version': 'fixture-1',
  'nutrients': _nutrients(),
  'reference_nutrients': {..._nutrients(), 'energy_kcal': 440},
  'source': _source(),
  'preparation': 'Pişmiş ürün',
  'limitations': 'Sentetik tarif örneği',
  'edible_basis': 'ready_to_eat_edible_portion',
  'source_verification': 'verified',
  'match_scope': 'specific_variant',
  'requires_user_confirmation': true,
  'estimate_note': 'Porsiyon için sentetik tahmin.',
};

MealEntry _entry({
  Json? calculation,
  String entryId = 'fixture-meal-01',
  String consumedOnLocal = '2026-12-21',
  DateTime? recordedAt,
  MealCategory? category,
}) => MealEntry.fromCalculation(
  result: NutritionCalculationResult.fromJson(calculation ?? _calculation()),
  entryId: entryId,
  recordedAtUtc: recordedAt ?? DateTime.utc(2026, 12, 22, 1),
  consumedOnLocal: consumedOnLocal,
  mealCategory: category,
);

void main() {
  test('copies the confirmed 150 g portion, preserving 660 kcal', () {
    final meal = _entry();
    expect(meal.schemaVersion, 1);
    expect(meal.foodId, 'baklava');
    expect(meal.profileId, 'baklava_fixture');
    expect(meal.portionG, 150);
    expect(meal.nutrients.energyKcal, 660);
    expect(meal.toJson(), isNot(contains('reference_nutrients')));
    expect(meal.nutrients.carbsAvailableG, isNull);
    expect(meal.nutrients.fatG, 0);
  });

  test('preserves decimal precision and provenance without recalculation', () {
    final input = _calculation()..['portion_g'] = 150.125;
    final meal = _entry(calculation: input);
    expect(meal.portionG, 150.125);
    expect(meal.nutrients.proteinG, 9.87654321);
    expect(meal.nutrients.carbsTotalG, 56.325);
    expect(meal.toJson()['source'], _source());
    expect(meal.catalogVersion, 'fixture-1');
    expect(meal.foodNameTr, 'Baklava');
    expect(meal.foodNameEn, 'Baklava');
    expect(meal.profileNameTr, 'Fıstıklı örnek');
    expect(meal.profileNameEn, 'Pistachio fixture');
    expect(meal.preparation, 'Pişmiş ürün');
    expect(meal.limitations, 'Sentetik tarif örneği');
    expect(meal.matchScope, 'specific_variant');
    expect(meal.estimateNote, 'Porsiyon için sentetik tahmin.');
  });

  test('round-trips all fields through JSON', () {
    final meal = _entry(category: MealCategory.snack);
    final json = meal.toJson();
    final restored = MealEntry.fromJson(jsonDecode(jsonEncode(json)));
    expect(restored.toJson(), json);
    expect(restored.nutrients.carbsAvailableG, isNull);
    expect(restored.nutrients.fatG, 0);
    expect(restored.recordedAtUtc.isUtc, isTrue);
  });

  test('supports each category code and omitted or null category', () {
    final json = _entry().toJson();
    expect(json['meal_category'], isNull);
    expect(
      MealEntry.fromJson(json..remove('meal_category')).mealCategory,
      isNull,
    );
    for (final category in MealCategory.values) {
      final entry = _entry(category: category);
      expect(entry.toJson()['meal_category'], category.name);
      expect(MealEntry.fromJson(entry.toJson()).mealCategory, category);
    }
    for (final invalid in ['brunch', 'Breakfast', '', 1, true]) {
      expect(
        () => MealEntry.fromJson({...json, 'meal_category': invalid}),
        throwsFormatException,
      );
    }
  });

  test('normalizes timestamps without changing the consumption day', () {
    final meal = MealEntry.fromJson({
      ..._entry().toJson(),
      'recorded_at_utc': '2026-12-21T22:30:00.123456-03:00',
    });
    expect(meal.recordedAtUtc, DateTime.utc(2026, 12, 22, 1, 30, 0, 123, 456));
    expect(meal.consumedOnLocal, '2026-12-21');
    expect(meal.toJson()['recorded_at_utc'], '2026-12-22T01:30:00.123456Z');
    final localTime = DateTime(2026, 12, 21, 15, 30);
    expect(_entry(recordedAt: localTime).recordedAtUtc, localTime.toUtc());
  });

  test('validates calendar days strictly and accepts leap days', () {
    expect(_entry(consumedOnLocal: '2024-02-29').consumedOnLocal, '2024-02-29');
    for (final invalid in [
      '2026-02-30',
      '2026-02-29',
      '2026-2-01',
      '0000-01-01',
      '2026-13-01',
      '2026-01-00',
      '2026-01-01T00:00:00Z',
      ' 2026-01-01',
    ]) {
      expect(() => _entry(consumedOnLocal: invalid), throwsFormatException);
      expect(
        () => MealEntry.fromJson({
          ..._entry().toJson(),
          'consumed_on_local': invalid,
        }),
        throwsFormatException,
      );
    }
  });

  test('rejects timestamps with rollover, invalid offsets or missing zone', () {
    for (final invalid in [
      '2026-02-30T00:00:00Z',
      '2026-12-21T24:00:00Z',
      '2026-12-21T00:00:60Z',
      '2026-12-21T00:00:00+02:60',
      '2026-12-21T00:00:00',
      '0001-01-01T00:00:00+01:00',
    ]) {
      expect(
        () => MealEntry.fromJson({
          ..._entry().toJson(),
          'recorded_at_utc': invalid,
        }),
        throwsFormatException,
      );
    }
  });

  test('rejects invalid local and catalog identifiers', () {
    for (final invalid in ['', ' ', '../fixture', 'x\n', 'a' * 65]) {
      expect(() => _entry(entryId: invalid), throwsFormatException);
    }
    for (final field in ['food_id', 'profile_id']) {
      for (final invalid in [
        '',
        'baklava/fixture',
        'baklava__fixture',
        'baklava\n',
      ]) {
        expect(
          () => MealEntry.fromJson({..._entry().toJson(), field: invalid}),
          throwsFormatException,
        );
      }
    }
  });

  test('accepts inclusive portion limits and rejects invalid portions', () {
    for (final bound in [0.01, 10000]) {
      expect(
        MealEntry.fromJson({..._entry().toJson(), 'portion_g': bound}).portionG,
        bound,
      );
    }
    for (final invalid in [
      0,
      0.009,
      10000.01,
      -1,
      double.nan,
      double.infinity,
      '150',
      null,
    ]) {
      expect(
        () => MealEntry.fromJson({..._entry().toJson(), 'portion_g': invalid}),
        throwsFormatException,
      );
    }
  });

  test(
    'rejects invalid nutrient values including nullable carbohydrate types',
    () {
      for (final key in _nutrients().keys) {
        for (final invalid in [-1, double.nan, double.infinity, '1', true]) {
          expect(
            () => MealEntry.fromJson({
              ..._entry().toJson(),
              'nutrients': {..._nutrients(), key: invalid},
            }),
            throwsFormatException,
          );
        }
        expect(
          () => MealEntry.fromJson({
            ..._entry().toJson(),
            'nutrients': _nutrients()..remove(key),
          }),
          throwsFormatException,
        );
      }
    },
  );

  test('rejects missing or mistyped fields and unsupported schemas safely', () {
    final json = _entry().toJson();
    expect(
      MealEntry.fromJson({...json}..remove('source_type')).sourceType,
      MealSourceType.verifiedCatalog,
    );
    for (final key in json.keys.where(
      (key) => key != 'meal_category' && key != 'source_type',
    )) {
      expect(
        () => MealEntry.fromJson({...json}..remove(key)),
        throwsFormatException,
      );
    }
    for (final invalid in [
      null,
      [],
      {...json, 'schema_version': 2},
      {...json, 'schema_version': '1'},
      {...json, 'food_name_tr': 23},
      {...json, 'requires_user_confirmation': false},
      {
        ...json,
        'source': {..._source(), 'fdc_id': 'bad'},
      },
      {...json, 'source': _source()..remove('fdc_id')},
      {...json, 'entry_id': 'TEST_PRIVATE/path'},
    ]) {
      expect(
        () => MealEntry.fromJson(invalid),
        throwsA(
          isA<FormatException>()
              .having((error) => error.source, 'source', isNull)
              .having(
                (error) => error.message,
                'message',
                isNot(contains('TEST_PRIVATE')),
              ),
        ),
      );
    }
  });

  test(
    'keeps immutable snapshot values when input or exported JSON changes',
    () {
      final calculation = _calculation();
      final meal = _entry(calculation: calculation);
      (calculation['nutrients'] as Json)['energy_kcal'] = 12;
      (calculation['source'] as Json)['source_record_id'] = 'new-catalog-id';
      calculation['catalog_version'] = 'fixture-2';
      final exported = meal.toJson();
      final restored = MealEntry.fromJson(exported);
      (exported['nutrients'] as Json)['energy_kcal'] = 0;
      (exported['source'] as Json)['source_record_id'] = 'other-record';
      exported['food_name_tr'] = 'Yeni katalog adı';
      for (final entry in [meal, restored]) {
        expect(entry.nutrients.energyKcal, 660);
        expect(entry.source.sourceRecordId, 'fixture-01');
        expect(entry.catalogVersion, 'fixture-1');
        expect(entry.foodNameTr, 'Baklava');
      }
    },
  );
}
