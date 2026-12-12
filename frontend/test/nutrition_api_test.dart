import 'dart:async';
import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:nutri_ai/models/nutrition_models.dart';
import 'package:nutri_ai/services/nutrition_api.dart';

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
  'nutrients': <String, Object?>{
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

const _profileId = 'baklava_usda_mixed_nuts';
const _host = 'http://127.0.0.1:8000';

NutritionCalculationRequest _request([num grams = 150]) =>
    NutritionCalculationRequest(
      profileId: _profileId,
      portionG: grams,
      confirmed: true,
    );

http.Response _json(Object? value, [int status = 200]) => http.Response.bytes(
  utf8.encode(jsonEncode(value)),
  status,
  headers: {'content-type': 'application/json'},
);

TypeMatcher<NutritionApiException> _failure(
  NutritionApiFailure failure, {
  int? status,
}) => isA<NutritionApiException>()
    .having((error) => error.failure, 'failure', failure)
    .having((error) => error.statusCode, 'statusCode', status);

final class _TrackingClient extends http.BaseClient {
  _TrackingClient(this.inner);

  final http.Client inner;
  int sendCount = 0;
  int closeCount = 0;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) {
    sendCount++;
    expect(request.followRedirects, isFalse);
    return inner.send(request);
  }

  @override
  void close() {
    closeCount++;
    inner.close();
  }
}

void main() {
  group('Başarılı HTTP çağrıları', () {
    test('GET yöntem, endpoint, Accept ve gövdesiz istek', () async {
      final client = MockClient((request) async {
        expect(request.method, 'GET');
        expect(request.url, Uri.parse('$_host/api/food/catalog'));
        expect(request.headers['accept'], 'application/json');
        expect(request.bodyBytes, isEmpty);
        return _json(_catalog());
      });
      addTearDown(client.close);
      final api = NutritionApi(client: client);
      expect(api.timeout, const Duration(seconds: 20));
      final catalog = await api.fetchCatalog();
      expect(catalog.catalogVersion, '1.0.0');
      expect(catalog.foods.first.nameTr, 'Aşure');
      expect(catalog.foods.first.profiles, isEmpty);
      final profile = catalog.foods.last.profiles.single;
      expect(profile.profileId, _profileId);
      expect(profile.nutrients.carbsAvailableG, isNull);
      expect(profile.source.license, 'CC0-1.0');
      expect(profile.source.attribution, _source()['attribution']);
      expect(profile.limitations, _details()['limitations']);
    });

    test('POST tam üç JSON alanı ve porsiyon ile referans ayrı', () async {
      final client = MockClient((request) async {
        expect(request.method, 'POST');
        expect(request.url, Uri.parse('$_host/api/food/nutrition/calculate'));
        expect(request.headers['accept'], 'application/json');
        expect(request.headers['content-type'], 'application/json');
        final body = jsonDecode(utf8.decode(request.bodyBytes)) as Json;
        expect(body, {
          'profile_id': _profileId,
          'portion_g': 150,
          'confirmed': true,
        });
        expect(body['portion_g'], isA<num>());
        expect(body['confirmed'], isA<bool>());
        return _json(_result());
      });
      addTearDown(client.close);
      final result = await NutritionApi(
        client: client,
      ).calculateNutrition(_request());
      expect(result.profileId, _profileId);
      expect(result.portionG, 150);
      expect(result.nutrients.energyKcal, 660);
      expect(result.nutrients.proteinG, 9.870000000000001);
      expect(result.nutrients.carbsTotalG, 56.324999999999996);
      expect(result.nutrients.carbsAvailableG, isNull);
      expect(result.referenceNutrients.energyKcal, 440);
      expect(result.referenceNutrients.carbsAvailableG, isNull);
      expect(result.catalogVersion, '1.0.0');
      expect(result.source.fdcId, 2708044);
      expect(result.source.originalFoodDescription, 'Baklava');
    });

    test('ondalıklı gramaj ve özel kök adresindeki slash', () async {
      final client = MockClient((request) async {
        expect(
          request.url,
          Uri.parse('http://localhost:8040/api/food/nutrition/calculate'),
        );
        final body = jsonDecode(utf8.decode(request.bodyBytes)) as Json;
        expect(body['portion_g'], 150.25);
        return _json(_result()..['portion_g'] = 150.25);
      });
      addTearDown(client.close);
      final api = NutritionApi(
        client: client,
        baseUrl: Uri.parse('http://localhost:8040/'),
      );
      expect((await api.calculateNutrition(_request(150.25))).portionG, 150.25);
    });

    test('eşdeğer double istek ve int yanıt kabul edilir', () async {
      final client = MockClient(
        (_) async => _json(_result()..['portion_g'] = 150),
      );
      addTearDown(client.close);
      final result = await NutritionApi(
        client: client,
      ).calculateNutrition(_request(150.0));
      expect(result.portionG, 150.0);
    });

    for (final (key, other) in <(String, Object)>[
      ('profile_id', 'yaprak_sarma_rice_meatless'),
      ('portion_g', 151),
    ]) {
      test('uyuşmayan $key reddedilir', () async {
        final client = MockClient((_) async => _json(_result()..[key] = other));
        addTearDown(client.close);
        await expectLater(
          NutritionApi(client: client).calculateNutrition(_request()),
          throwsA(
            _failure(NutritionApiFailure.mismatchedCalculation, status: 200),
          ),
        );
      });
    }
  });

  group('HTTP hataları', () {
    test(
      '400 metin bilgisi korunur, ham metin kullanıcı mesajına girmez',
      () async {
        const serverText = r'Traceback: C:\private\nutrition.py';
        final client = MockClient(
          (_) async => _json({'detail': serverText}, 400),
        );
        addTearDown(client.close);
        await expectLater(
          NutritionApi(client: client).calculateNutrition(_request()),
          throwsA(
            _failure(NutritionApiFailure.httpRejected, status: 400)
                .having((e) => e.apiError?.statusCode, 'HTTP durum kodu', 400)
                .having(
                  (e) => (e.apiError!.detail as NutritionTextErrorDetail).text,
                  'metaveri',
                  serverText,
                )
                .having(
                  (e) => e.message,
                  'mesaj',
                  'Gönderilen besin isteği okunamadı.',
                )
                .having(
                  (e) => e.toString(),
                  'güvenli istisna',
                  isNot(contains(serverText)),
                ),
          ),
        );
      },
    );

    for (final (status, code, catalog) in [
      (404, 'profile_not_found', false),
      (404, 'food_not_found', false),
      (422, 'invalid_portion', false),
      (500, 'nutrition_catalog_unavailable', false),
      (500, 'nutrition_catalog_unavailable', true),
    ]) {
      test('$status $code, katalog isteği: $catalog', () async {
        const serverText = 'Dahili sunucu bilgisi';
        final client = MockClient(
          (_) async => _json({
            'detail': {'code': code, 'message': serverText},
          }, status),
        );
        addTearDown(client.close);
        final api = NutritionApi(client: client);
        await expectLater(
          catalog ? api.fetchCatalog() : api.calculateNutrition(_request()),
          throwsA(
            _failure(NutritionApiFailure.httpRejected, status: status)
                .having(
                  (e) => e.apiError?.statusCode,
                  'HTTP durum kodu',
                  status,
                )
                .having(
                  (e) =>
                      (e.apiError!.detail as NutritionServiceErrorDetail).code,
                  'kod',
                  code,
                )
                .having(
                  (e) => e.message,
                  'güvenli kullanıcı mesajı',
                  isNot(contains(serverText)),
                ),
          ),
        );
      });
    }

    test('422 doğrulama listesinde alan konumu ve türü korunur', () async {
      final client = MockClient(
        (_) async => _json({
          'detail': [
            {
              'loc': ['body', 'portion_g'],
              'msg': 'Range',
              'type': 'greater_than_equal',
            },
            {
              'loc': ['body', 13],
              'msg': 'JSON decode error',
              'type': 'json_invalid',
            },
          ],
        }, 422),
      );
      addTearDown(client.close);
      await expectLater(
        NutritionApi(client: client).calculateNutrition(_request()),
        throwsA(
          _failure(NutritionApiFailure.httpRejected, status: 422)
              .having(
                (e) => (e.apiError!.detail as NutritionValidationErrorDetail)
                    .issues
                    .map((issue) => issue.loc)
                    .toList(),
                'alan konumları',
                [
                  ['body', 'portion_g'],
                  ['body', 13],
                ],
              )
              .having(
                (e) => (e.apiError!.detail as NutritionValidationErrorDetail)
                    .issues
                    .first
                    .type,
                'doğrulama türü',
                'greater_than_equal',
              )
              .having(
                (e) => e.message,
                'mesaj',
                'Besin profili, gramaj veya onay bilgilerini kontrol edin.',
              ),
        ),
      );
    });

    test('beklenmeyen HTTP durumu ayrı ele alınır', () async {
      final client = MockClient((_) async => _json(_catalog(), 201));
      addTearDown(client.close);
      await expectLater(
        NutritionApi(client: client).fetchCatalog(),
        throwsA(_failure(NutritionApiFailure.unexpectedStatus, status: 201)),
      );
    });

    for (final body in ['', '<html>sunucu</html>', '{}', '{"detail":42}']) {
      test('bozuk hata gövdesinde HTTP durumu korunur: $body', () async {
        final client = MockClient((_) async => http.Response(body, 500));
        addTearDown(client.close);
        await expectLater(
          NutritionApi(client: client).fetchCatalog(),
          throwsA(
            _failure(NutritionApiFailure.httpRejected, status: 500)
                .having((e) => e.apiError, 'ayrıştırılmış gövde', isNull)
                .having(
                  (e) => e.message,
                  'mesaj',
                  'Besin kataloğuna şu anda erişilemiyor.',
                ),
          ),
        );
      });
    }
  });

  group('Bağlantı ve veri hataları', () {
    test('katalog isteği yanıt başlığından önce zaman aşımına uğrar', () async {
      final pending = Completer<http.Response>();
      final client = MockClient((_) => pending.future);
      addTearDown(client.close);
      final api = NutritionApi(
        client: client,
        timeout: const Duration(milliseconds: 5),
      );
      await expectLater(
        api.fetchCatalog(),
        throwsA(_failure(NutritionApiFailure.timeout)),
      );
      pending.complete(_json(_catalog()));
    });

    test('hesaplama yanıtının gövde akışı da timeout kapsamındadır', () async {
      final responseBody = StreamController<List<int>>();
      final client = MockClient.streaming((request, body) async {
        await body.drain<void>();
        return http.StreamedResponse(responseBody.stream, 200);
      });
      addTearDown(client.close);
      addTearDown(responseBody.close);
      final api = NutritionApi(
        client: client,
        timeout: const Duration(milliseconds: 5),
      );
      await expectLater(
        api.calculateNutrition(_request()),
        throwsA(_failure(NutritionApiFailure.timeout)),
      );
      expect(responseBody.hasListener, isTrue);
    });

    test('ClientException güvenli bağlantı hatasına çevrilir', () async {
      final client = MockClient(
        (_) async => throw http.ClientException(r'Private C:\server\path'),
      );
      addTearDown(client.close);
      await expectLater(
        NutritionApi(client: client).fetchCatalog(),
        throwsA(
          _failure(NutritionApiFailure.connection).having(
            (e) => e.message,
            'mesaj',
            'Besin sunucusuna bağlanılamadı.',
          ),
        ),
      );
    });

    for (final (name, response, failure) in [
      (
        'UTF-8',
        http.Response.bytes([0xff], 200),
        NutritionApiFailure.invalidUtf8,
      ),
      ('bozuk JSON', http.Response('{', 200), NutritionApiFailure.invalidJson),
      ('boş gövde', http.Response('', 200), NutritionApiFailure.invalidJson),
      ('liste', _json([]), NutritionApiFailure.invalidShape),
      ('string', _json('katalog'), NutritionApiFailure.invalidShape),
      (
        'eksik alan',
        _json(_catalog()..remove('catalog_version')),
        NutritionApiFailure.invalidModel,
      ),
      (
        'yanlış tür',
        _json(_catalog()..['foods'] = 'liste'),
        NutritionApiFailure.invalidModel,
      ),
    ]) {
      test('200 yanıtında geçersiz $name reddedilir', () async {
        final client = MockClient((_) async => response);
        addTearDown(client.close);
        await expectLater(
          NutritionApi(client: client).fetchCatalog(),
          throwsA(_failure(failure, status: 200)),
        );
      });
    }

    test('geçersiz besin değeri hesaplama sonucu olarak dönmez', () async {
      final client = MockClient((_) async {
        final data = _result();
        (data['nutrients'] as Json)['energy_kcal'] = -1;
        return _json(data);
      });
      addTearDown(client.close);
      await expectLater(
        NutritionApi(client: client).calculateNutrition(_request()),
        throwsA(_failure(NutritionApiFailure.invalidModel, status: 200)),
      );
    });
  });

  group('İstemci yaşam döngüsü', () {
    test(
      'enjekte edilen istemci kapatılmaz, başarısız istek yeniden gönderilmez',
      () async {
        final client = _TrackingClient(
          MockClient((_) async => http.Response('', 503)),
        );
        addTearDown(client.close);
        final api = NutritionApi(client: client);
        await expectLater(
          api.fetchCatalog(),
          throwsA(_failure(NutritionApiFailure.unexpectedStatus, status: 503)),
        );
        expect(client.sendCount, 1);
        expect(client.closeCount, 0);
      },
    );

    test('katalog önbelleğe alınmaz ve kök URL adresi doğrulanır', () async {
      final client = _TrackingClient(
        MockClient((_) async => _json(_catalog())),
      );
      addTearDown(client.close);
      final api = NutritionApi(client: client);
      await api.fetchCatalog();
      await api.fetchCatalog();
      expect(client.sendCount, 2);
      expect(
        () => NutritionApi(
          client: client,
          baseUrl: Uri.parse('http://localhost/api/food'),
        ),
        throwsArgumentError,
      );
    });
  });
}
