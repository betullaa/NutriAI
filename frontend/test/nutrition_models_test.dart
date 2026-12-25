import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:nutri_ai/models/nutrition_models.dart';

typedef Json = Map<String, Object?>;

Json _reference() => {
  'energy_kcal': 440,
  'protein_g': 6.58,
  'carbs_total_g': 37.55,
  'carbs_available_g': null,
  'fat_g': 29.34,
  'fiber_g': 2.5,
};

Json _source() => {
  'source_id': 'usda_fndds_2021_2023',
  'source_record_id': '53441110',
  'original_food_description': 'Baklava',
  'source_release': 'FNDDS 2021–2023 At A Glance (2024-10)',
  'source_url': 'https://fdc.nal.usda.gov/food-details/2708044/nutrients',
  'license': 'CC0-1.0',
  'attribution':
      'U.S. Department of Agriculture, Agricultural Research Service. '
      '2024. USDA Food and Nutrient Database for Dietary Studies 2021–2023.',
  'method': 'published_survey_composition',
  'fndds_food_code': '53441110',
  'fdc_id': 2708044,
};

Json _details() => {
  'profile_id': 'baklava_usda_mixed_nuts',
  'preparation':
      'Yufka, tereyağı, şerbet, badem, ceviz ve Antep fıstığı ile hazırlanan baklava.',
  'limitations':
      'Kaynakta Kadayif ek açıklaması bulunur. Profil belirli bir yöresel baklava çeşidini temsil etmez.',
  'edible_basis': 'ready_to_eat_edible_portion',
  'source_verification': 'verified',
  'match_scope': 'general_reference',
  'requires_user_confirmation': true,
  'source': _source(),
};

Json _profile() => {
  ..._details(),
  'name_tr': 'Karışık kuruyemişli baklava (USDA referansı)',
  'name_en': 'Mixed-nut baklava (USDA reference)',
  'basis_g': 100,
  'nutrients': _reference(),
};

Json _asure() => {
  'food_id': 'asure',
  'model_class': 'asure',
  'name_tr': 'Aşure',
  'name_en': 'Ashure',
  'aliases': <String>["Noah's pudding"],
  'nutrition_available': false,
  'profiles': <Json>[],
};

Json _baklava() => {
  'food_id': 'baklava',
  'model_class': 'baklava',
  'name_tr': 'Baklava',
  'name_en': 'Baklava',
  'aliases': <String>[],
  'nutrition_available': true,
  'profiles': [_profile()],
};

Json _catalog() => {
  'schema_version': '1.0.0',
  'catalog_version': '1.0.0',
  'reference_basis_g': 100,
  'nutrient_definitions': <String, Json>{
    'energy_kcal': {
      'unit': 'kcal',
      'name_tr': 'Enerji',
      'source_name': 'Energy (kcal)',
      'fdc_nutrient_id': 1008,
    },
    'carbs_available_g': {
      'unit': 'g',
      'name_tr': 'Kullanılabilir karbonhidrat',
    },
  },
  'foods': [_asure(), _baklava()],
};

const _note =
    'Değerler kaynak profilinden hesaplanan tahminlerdir. '
    'Gramaj kullanıcı girdisidir ve fotoğraftan ölçülmez.';

Json _result() => {
  ..._details(),
  'food_id': 'baklava',
  'food_name_tr': 'Baklava',
  'food_name_en': 'Baklava',
  'profile_name_tr': 'Karışık kuruyemişli baklava (USDA referansı)',
  'profile_name_en': 'Mixed-nut baklava (USDA reference)',
  'portion_g': 150.0,
  'reference_basis_g': 100,
  'catalog_version': '1.0.0',
  'nutrients': {
    'energy_kcal': 660.0,
    'protein_g': 9.870000000000001,
    'carbs_total_g': 56.324999999999996,
    'carbs_available_g': null,
    'fat_g': 44.01,
    'fiber_g': 3.75,
  },
  'reference_nutrients': _reference(),
  'estimate_note': _note,
};

Object? _wire(Json value) => jsonDecode(jsonEncode(value));

void main() {
  group('Katalog', () {
    test('HTTP JSON yapısı, profilli ve profilsiz yemekler korunur', () {
      final catalog = NutritionCatalog.fromJson(_wire(_catalog()));
      expect(catalog.schemaVersion, '1.0.0');
      expect(catalog.catalogVersion, '1.0.0');
      expect(catalog.referenceBasisG, 100);
      final energy = catalog.nutrientDefinitions['energy_kcal']!;
      expect(
        (energy.unit, energy.nameTr, energy.sourceName, energy.fdcNutrientId),
        ('kcal', 'Enerji', 'Energy (kcal)', 1008),
      );
      final optional = catalog.nutrientDefinitions['carbs_available_g']!;
      expect([
        optional.sourceName,
        optional.definitionTr,
        optional.fdcNutrientId,
      ], everyElement(isNull));
      final asure = catalog.foods.first;
      expect(
        (asure.foodId, asure.nameTr, asure.nutritionAvailable),
        ('asure', 'Aşure', false),
      );
      expect(asure.profiles, isEmpty);
      final baklava = catalog.foods.last;
      expect(baklava.nutritionAvailable, isTrue);
      expect(baklava.aliases, isEmpty);
      expect(baklava.profiles.single.profileId, 'baklava_usda_mixed_nuts');
    });

    test('şema ve katalog sürümü ile yemek ve model kimlikleri ayrıdır', () {
      final json = _catalog()
        ..['catalog_version'] = '1.2.0'
        ..['foods'] = [_baklava()..['food_id'] = 'baklava_reference'];
      final catalog = NutritionCatalog.fromJson(json);
      expect(
        (catalog.schemaVersion, catalog.catalogVersion),
        ('1.0.0', '1.2.0'),
      );
      expect(
        (catalog.foods.single.foodId, catalog.foods.single.modelClass),
        ('baklava_reference', 'baklava'),
      );
    });

    test('katalog sabit profil sayısı gerektirmez', () {
      final profiles = List.generate(
        8,
        (i) => _profile()..['profile_id'] = 'baklava_$i',
      );
      final food = _baklava()..['profiles'] = profiles;
      final catalog = NutritionCatalog.fromJson(_catalog()..['foods'] = [food]);
      expect(catalog.foods.single.profiles, hasLength(8));
    });

    test('tekrarlanan yemek kimliği reddedilir', () {
      expect(
        () => NutritionCatalog.fromJson(
          _catalog()..['foods'] = [_asure(), _asure()],
        ),
        throwsFormatException,
      );
    });

    test('farklı yemeklerde tekrarlanan profil kimliği reddedilir', () {
      final other = _baklava()
        ..['food_id'] = 'baska_yemek'
        ..['model_class'] = null;
      expect(
        () => NutritionCatalog.fromJson(
          _catalog()..['foods'] = [_baklava(), other],
        ),
        throwsFormatException,
      );
    });

    test('model sınıfı null olan kayıt eski v1 kayıtla birlikte okunur', () {
      final independent = _baklava()
        ..['food_id'] = 'pepperonili_pizza'
        ..['name_en'] = 'Pepperoni pizza'
        ..['profiles'] = [
          _profile()
            ..['profile_id'] = 'pepperonili_pizza_fndds_58106555'
            ..['source'] = (_source()
              ..['source_record_id'] = '58106555'
              ..['fndds_food_code'] = '58106555'
              ..['fdc_id'] = null
              ..['source_url'] = 'https://fdc.nal.usda.gov/download-datasets/'),
        ]
        ..['model_class'] = null;
      final catalog = NutritionCatalog.fromJson(
        _catalog()
          ..['catalog_version'] = '1.1.0'
          ..['foods'] = [_asure(), independent],
      );
      expect(catalog.catalogVersion, '1.1.0');
      expect(catalog.foods.map((food) => food.modelClass), ['asure', null]);
      expect(catalog.foods.last.profiles.single.source.fdcId, isNull);
    });

    test('geçersiz ve tekrarlanan model sınıfları reddedilir', () {
      for (final invalid in ['', 'Pilot Class', 25, 'asure']) {
        final other = _asure()
          ..['food_id'] = 'pilot'
          ..['model_class'] = invalid;
        expect(
          () => NutritionCatalog.fromJson(
            _catalog()..['foods'] = [_asure(), other],
          ),
          throwsFormatException,
        );
      }
    });

    for (final invalid in [
      _asure()..['nutrition_available'] = true,
      _baklava()..['nutrition_available'] = false,
    ]) {
      test(
        'profil bulunabilirliği uyuşmazlığı reddedilir: ${invalid['food_id']}',
        () {
          expect(() => CatalogFood.fromJson(invalid), throwsFormatException);
        },
      );
    }

    test('yanlış şema, referans, kimlik ve JSON türü reddedilir', () {
      expect(
        () =>
            NutritionCatalog.fromJson(_catalog()..['schema_version'] = '2.0.0'),
        throwsFormatException,
      );
      expect(
        () => NutritionCatalog.fromJson(_catalog()..['reference_basis_g'] = 50),
        throwsFormatException,
      );
      expect(
        () => CatalogFood.fromJson(_asure()..['food_id'] = 'Aşure 1'),
        throwsFormatException,
      );
      expect(() => NutritionCatalog.fromJson([]), throwsFormatException);
    });

    test('besin tanımında birim ve isteğe bağlı alan türleri denetlenir', () {
      expect(
        () => NutrientDefinition.fromJson({'unit': 'mg', 'name_tr': 'Enerji'}),
        throwsFormatException,
      );
      expect(
        () => NutrientDefinition.fromJson({
          'unit': 'g',
          'name_tr': 'Yağ',
          'definition_tr': 1,
        }),
        throwsFormatException,
      );
    });

    test('girdi değişiklikleri ve koleksiyon mutasyonu modele yansımaz', () {
      final asure = _asure();
      final foods = [asure, _baklava()];
      final json = _catalog()..['foods'] = foods;
      final catalog = NutritionCatalog.fromJson(json);
      (asure['aliases'] as List<String>).clear();
      (json['nutrient_definitions'] as Map<String, Json>).clear();
      foods.clear();
      expect(catalog.foods, hasLength(2));
      expect(catalog.foods.first.aliases, ["Noah's pudding"]);
      expect(catalog.nutrientDefinitions, hasLength(2));
      expect(() => catalog.foods.clear(), throwsUnsupportedError);
      expect(() => catalog.foods.first.aliases.clear(), throwsUnsupportedError);
      expect(() => catalog.foods.last.profiles.clear(), throwsUnsupportedError);
      expect(() => catalog.nutrientDefinitions.clear(), throwsUnsupportedError);
    });

    test('bilinmeyen ek yanıt alanları ayrıştırmayı bozmaz', () {
      final catalog = NutritionCatalog.fromJson(
        _catalog()..['future_field'] = true,
      );
      expect(catalog.foods, hasLength(2));
    });
  });

  group('Besin değerleri', () {
    test('int, double, gerçek sıfır ve açık null korunur', () {
      final values = NutritionValues.fromJson(_reference()..['fiber_g'] = 0);
      expect(values.energyKcal, 440.0);
      expect(values.proteinG, 6.58);
      expect(values.fiberG, 0.0);
      expect(values.carbsAvailableG, isNull);
      final withAvailable = NutritionValues.fromJson(
        _reference()..['carbs_available_g'] = 0,
      );
      expect(withAvailable.carbsAvailableG, 0.0);
    });

    for (final invalid in <Object?>[
      '440',
      true,
      -1,
      double.nan,
      double.infinity,
      double.negativeInfinity,
      null,
    ]) {
      test('geçersiz temel besin değeri reddedilir: $invalid', () {
        expect(
          () =>
              NutritionValues.fromJson(_reference()..['energy_kcal'] = invalid),
          throwsFormatException,
        );
      });
    }

    for (final missing in ['energy_kcal', 'carbs_available_g']) {
      test('eksik zorunlu besin alanı reddedilir: $missing', () {
        expect(
          () => NutritionValues.fromJson(_reference()..remove(missing)),
          throwsFormatException,
        );
      });
    }
  });

  group('Kaynak ve profil', () {
    test('kaynak kimlikleri, lisans, atıf ve bağlantı korunur', () {
      final source = NutritionSource.fromJson(_source());
      expect(source.sourceId, 'usda_fndds_2021_2023');
      expect(source.sourceRecordId, '53441110');
      expect(source.fnddsFoodCode, '53441110');
      expect(source.fdcId, 2708044);
      expect(source.license, 'CC0-1.0');
      expect(source.attribution, _source()['attribution']);
      expect(source.sourceRelease, _source()['source_release']);
      expect(source.sourceUrl, _source()['source_url']);
    });

    test('FNDDS isteğe bağlı, FDC zorunlu ve null olabilir', () {
      final absentFndds = _source()..remove('fndds_food_code');
      final source = NutritionSource.fromJson(absentFndds..['fdc_id'] = null);
      expect(source.fnddsFoodCode, isNull);
      expect(source.fdcId, isNull);
      expect(
        () => NutritionSource.fromJson(_source()..remove('fdc_id')),
        throwsFormatException,
      );
      expect(
        () =>
            NutritionSource.fromJson(_source()..['fndds_food_code'] = 53441110),
        throwsFormatException,
      );
      expect(
        () => NutritionSource.fromJson(_source()..['fdc_id'] = '2708044'),
        throwsFormatException,
      );
    });

    test('hazırlama, sınırlar, kapsam ve kullanıcı onayı korunur', () {
      final profile = NutritionProfile.fromJson(_profile());
      expect(profile.preparation, _details()['preparation']);
      expect(profile.limitations, _details()['limitations']);
      expect(profile.matchScope, 'general_reference');
      expect(profile.requiresUserConfirmation, isTrue);
      final variant = NutritionProfile.fromJson(
        _profile()..['match_scope'] = 'specific_variant',
      );
      expect(variant.matchScope, 'specific_variant');
    });

    test('geçersiz ağırlık, yenilebilir temel, kapsam ve onay reddedilir', () {
      for (final change in [
        {'basis_g': 50},
        {'edible_basis': 'raw'},
        {'source_verification': 'unverified'},
        {'match_scope': 'all'},
        {'requires_user_confirmation': false},
      ]) {
        expect(
          () => NutritionProfile.fromJson({..._profile(), ...change}),
          throwsFormatException,
        );
      }
    });
  });

  group('Hesaplama isteği', () {
    test('JSON yalnızca profil, sayısal gramaj ve açık onay içerir', () {
      final request = NutritionCalculationRequest(
        profileId: 'baklava_usda_mixed_nuts',
        portionG: 150,
        confirmed: true,
      );
      final wire = _wire(request.toJson()) as Map<String, dynamic>;
      expect(wire, {
        'profile_id': 'baklava_usda_mixed_nuts',
        'portion_g': 150,
        'confirmed': true,
      });
      expect(wire['portion_g'], isA<num>());
      expect(wire['confirmed'], isA<bool>());
    });

    for (final portion in [0.01, 10000, 150.25]) {
      test('geçerli gramaj korunur: $portion', () {
        final request = NutritionCalculationRequest(
          profileId: 'Exact_ID',
          portionG: portion,
          confirmed: true,
        );
        expect(request.toJson()['portion_g'], portion);
        expect(request.toJson()['profile_id'], 'Exact_ID');
      });
    }

    for (final portion in [
      0.009,
      10000.01,
      0,
      -1,
      double.nan,
      double.infinity,
      double.negativeInfinity,
    ]) {
      test('geçersiz gramaj reddedilir: $portion', () {
        expect(
          () => NutritionCalculationRequest(
            profileId: 'baklava',
            portionG: portion,
            confirmed: true,
          ),
          throwsArgumentError,
        );
      });
    }

    test('boş kimlik ve onaysız istek reddedilir', () {
      for (final id in ['', ' \t ']) {
        expect(
          () => NutritionCalculationRequest(
            profileId: id,
            portionG: 150,
            confirmed: true,
          ),
          throwsArgumentError,
        );
      }
      expect(
        () => NutritionCalculationRequest(
          profileId: 'baklava',
          portionG: 150,
          confirmed: false,
        ),
        throwsArgumentError,
      );
    });
  });

  group('Hesaplama sonucu', () {
    test('150 g baklava ve 100 g referans ham hassasiyetle ayrı okunur', () {
      final result = NutritionCalculationResult.fromJson(_wire(_result()));
      final serving = result.nutrients;
      final reference = result.referenceNutrients;
      expect(identical(serving, reference), isFalse);
      expect(
        [
          serving.energyKcal,
          serving.proteinG,
          serving.carbsTotalG,
          serving.carbsAvailableG,
          serving.fatG,
          serving.fiberG,
        ],
        [660, 9.870000000000001, 56.324999999999996, null, 44.01, 3.75],
      );
      expect(
        [
          reference.energyKcal,
          reference.proteinG,
          reference.carbsTotalG,
          reference.carbsAvailableG,
          reference.fatG,
          reference.fiberG,
        ],
        [440, 6.58, 37.55, null, 29.34, 2.5],
      );
      expect(
        (
          result.foodId,
          result.portionG,
          result.referenceBasisG,
          result.catalogVersion,
        ),
        ('baklava', 150.0, 100, '1.0.0'),
      );
      expect(result.source.fdcId, 2708044);
      expect(result.source.attribution, _source()['attribution']);
      expect(result.limitations, _details()['limitations']);
      expect(result.estimateNote, _note);
    });

    test(
      'estimate_note yoksa backend varsayılanı kullanılır, yanlış tür reddedilir',
      () {
        expect(
          NutritionCalculationResult.fromJson(
            _result()..remove('estimate_note'),
          ).estimateNote,
          _note,
        );
        for (final bad in [false, null]) {
          expect(
            () => NutritionCalculationResult.fromJson(
              _result()..['estimate_note'] = bad,
            ),
            throwsFormatException,
          );
        }
      },
    );

    test('eksik referans veya yanlış türde zorunlu alan reddedilir', () {
      expect(
        () => NutritionCalculationResult.fromJson(
          _result()..remove('reference_nutrients'),
        ),
        throwsFormatException,
      );
      expect(
        () => NutritionCalculationResult.fromJson(
          _result()..['portion_g'] = '150',
        ),
        throwsFormatException,
      );
    });
  });

  group('API hata gövdeleri', () {
    test('400 metin ve dışarıdan verilen durum kodu korunur', () {
      final error = NutritionApiError.fromJson({
        'detail': 'There was an error parsing the body',
        'status_code': 500,
      }, statusCode: 400);
      expect(error.statusCode, 400);
      expect(
        (error.detail as NutritionTextErrorDetail).text,
        'There was an error parsing the body',
      );
    });

    for (final example in [
      (404, 'profile_not_found', 'Besin profili bulunamadı.'),
      (422, 'invalid_portion', 'Porsiyon gramajı geçersiz.'),
      (500, 'nutrition_catalog_unavailable', 'Besin kataloğuna erişilemiyor.'),
    ]) {
      final (status, code, message) = example;
      test('$status servis hata nesnesi korunur', () {
        final error = NutritionApiError.fromJson({
          'detail': {'code': code, 'message': message},
        }, statusCode: status);
        final detail = error.detail as NutritionServiceErrorDetail;
        expect((error.statusCode, detail.code, detail.message), example);
      });
    }

    test(
      '422 listesi, birden fazla hata ve string/tamsayı konumları korunur',
      () {
        final error = NutritionApiError.fromJson(
          _wire({
            'detail': [
              {
                'loc': ['body', 'portion_g'],
                'msg': 'Input should be greater than or equal to 0.01',
                'type': 'greater_than_equal',
              },
              {
                'loc': ['body', 13],
                'msg': 'JSON decode error',
                'type': 'json_invalid',
              },
            ],
          }),
          statusCode: 422,
        );
        final detail = error.detail as NutritionValidationErrorDetail;
        expect(detail.issues, hasLength(2));
        expect(detail.issues.first.loc, ['body', 'portion_g']);
        expect(detail.issues.last.loc, ['body', 13]);
        expect(detail.issues.last.msg, 'JSON decode error');
        expect(detail.issues.last.type, 'json_invalid');
        expect(() => detail.issues.clear(), throwsUnsupportedError);
        expect(() => detail.issues.last.loc.clear(), throwsUnsupportedError);
      },
    );

    for (final (index, malformed) in <Json>[
      {},
      {'detail': 4},
      {
        'detail': {'code': 'invalid_portion'},
      },
      {
        'detail': [
          {
            'loc': ['body', true],
            'msg': 'Malformed',
            'type': 'invalid',
          },
        ],
      },
    ].indexed) {
      test('bozuk hata gövdesi FormatException üretir: $index', () {
        expect(
          () => NutritionApiError.fromJson(malformed, statusCode: 422),
          throwsFormatException,
        );
      });
    }
  });
}
