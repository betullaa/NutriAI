import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:image_picker/image_picker.dart';
import 'package:nutri_ai/app/theme.dart';
import 'package:nutri_ai/main.dart';
import 'package:nutri_ai/models/meal_entry.dart';
import 'package:nutri_ai/screens/user_profile_screen.dart';
import 'package:nutri_ai/services/local_meal_repository.dart';
import 'package:nutri_ai/services/local_user_profile_repository.dart';
import 'package:nutri_ai/services/meal_repository.dart';
import 'package:nutri_ai/widgets/meal_save_dialog.dart';

import 'support/intake_fixture.dart';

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

const _manual = 'Manuel yemek seç';
const _suggestions = 'Yemek önerilerini incele';
const _confirm = 'Yemeği onayla';
const _cancel = 'Yemek seçimini iptal et';
const _approved = 'Onaylanan yemek';
const _missingProfile =
    'Bu yemek için henüz doğrulanmış besin profili bulunmuyor.';
const _loading = 'Yemek kataloğu yükleniyor…';

class _Picker extends ImagePicker {
  _Picker({this.name = 'test.png', this.sizeBytes});

  final String name;
  final int? sizeBytes;
  bool cancelNext = false;

  @override
  Future<XFile?> pickImage({
    required ImageSource source,
    double? maxWidth,
    double? maxHeight,
    int? imageQuality,
    CameraDevice preferredCameraDevice = CameraDevice.rear,
    bool requestFullMetadata = true,
  }) async {
    expect(source, ImageSource.gallery);
    if (cancelNext) {
      cancelNext = false;
      return null;
    }
    final png = base64Decode(
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDw'
      'AEhQGAhKmMIQAAAABJRU5ErkJggg==',
    );
    final bytes = sizeBytes == null
        ? png
        : (Uint8List(sizeBytes!)..setRange(0, png.length, png));
    return XFile.fromData(bytes, path: name, name: name, mimeType: 'image/png');
  }
}

Json _predicted({
  String source = 'mobilenet',
  String foodName = 'baklava',
  String displayName = 'Model tahmini: Baklava',
  bool measured = true,
  List<Json> top3 = const [],
}) => {
  'status': 'predicted',
  'source': source,
  'food_name': foodName,
  'display_name': displayName,
  'confidence_measured': measured,
  'confidence': 0.93,
  'top3_predictions': top3,
};

http.Response _json(Json value, [int status = 200]) => http.Response.bytes(
  utf8.encode(jsonEncode(value)),
  status,
  headers: {'content-type': 'application/json; charset=utf-8'},
);

class _Api {
  _Api({
    this.catalogReply,
    this.analysisReply,
    this.calculationReply,
    void Function(http.Request)? inspectRequest,
  }) {
    client = MockClient((request) async {
      inspectRequest?.call(request);
      switch (request.url.path) {
        case '/api/food/catalog':
          expect(request.method, 'GET');
          catalogCalls++;
          final reply = catalogReply;
          return reply == null ? _json(_catalog()) : reply();
        case '/api/food/analyze':
          expect(request.method, 'POST');
          analysisCalls++;
          final reply = analysisReply;
          return reply == null ? _json(_predicted()) : reply();
        case '/api/food/nutrition/calculate':
          final reply = calculationReply;
          if (reply == null) fail('Beklenmeyen porsiyon hesabı isteği.');
          expect(request.method, 'POST');
          expect(request.headers['content-type'], 'application/json');
          final payload = jsonDecode(utf8.decode(request.bodyBytes)) as Json;
          calculationRequests.add(payload);
          return reply(payload);
        default:
          fail('Beklenmeyen HTTP isteği: ${request.url.path}');
      }
    });
    addTearDown(client.close);
  }

  final Future<http.Response> Function()? catalogReply;
  final Future<http.Response> Function()? analysisReply;
  final Future<http.Response> Function(Json)? calculationReply;
  final calculationRequests = <Json>[];
  late final MockClient client;
  int catalogCalls = 0;
  int analysisCalls = 0;
}

final class _StoredPrivacyFixture implements UserProfileRecordStore {
  const _StoredPrivacyFixture({this.containsProfile = true});

  final bool containsProfile;

  @override
  Future<String?> read() async => containsProfile
      ? jsonEncode({
          'profile_id': 'synthetic-private-id',
          'schema_version': 2,
          'display_name': 'SyntheticPrivateName',
          'daily_goals': {'energy_kcal': 927.625},
        })
      : null;

  @override
  Future<void> write(String json) async => fail('Beklenmeyen profil yazımı.');

  @override
  Future<void> remove() async => fail('Beklenmeyen profil silme işlemi.');
}

final class _ManualMealStore implements MealRecordStore {
  String? value;
  @override
  Future<Object?> read() async => value;
  @override
  Future<void> write(String json) async => value = json;
  @override
  Future<void> remove() async => value = null;
}

Widget _app(
  _Api api,
  _Picker picker, {
  MealRepository? meals,
  DateTime Function() now = DateTime.now,
}) => MaterialApp(
  theme: NutriTheme.lightTheme,
  locale: NutriApp.locale,
  supportedLocales: NutriApp.supportedLocales,
  localizationsDelegates: NutriApp.localizationDelegates,
  home: NutriHomeScreen(
    httpClient: api.client,
    imagePicker: picker,
    mealRepository: meals,
    now: now,
    profileRepository: LocalUserProfileRepository.withStore(
      const _StoredPrivacyFixture(containsProfile: false),
    ),
  ),
);

Finder _label(String label) => find.text(label);
Finder _food(String id) => find.byKey(ValueKey('nutrition-food-$id'));
Finder get _search => find.byKey(const ValueKey('nutrition-food-search'));

Future<void> _tap(
  WidgetTester tester,
  Finder finder, {
  bool settle = true,
}) async {
  await tester.ensureVisible(finder);
  await tester.tap(finder);
  if (settle) {
    await tester.pumpAndSettle();
  } else {
    await tester.pump();
  }
}

Future<void> _tab(WidgetTester tester, String label) => _tap(
  tester,
  find.descendant(of: find.byType(NavigationBar), matching: _label(label)),
);

Future<void> _open(
  WidgetTester tester,
  _Api api,
  _Picker picker, {
  MealRepository? meals,
  DateTime Function() now = DateTime.now,
}) async {
  await tester.pumpWidget(_app(api, picker, meals: meals, now: now));
  await _tab(tester, 'Analiz');
}

Future<void> _choosePhoto(WidgetTester tester) async {
  final first = _label('Galeriden Fotoğraf Seç');
  await _tap(
    tester,
    first.evaluate().isEmpty ? _label('Başka Fotoğraf Seç') : first,
  );
}

Future<void> _analyze(WidgetTester tester) =>
    _tap(tester, _label('Yemeği Analiz Et'));

Future<void> _manualSelect(WidgetTester tester, String id) async {
  await _tap(tester, _label(_manual));
  await _tap(tester, _food(id));
  await _tap(tester, _label(_confirm));
}

void main() {
  testWidgets(
    'Profilsiz katalog adayından düzenlenebilir boş manuel forma ve onaylı kayda geçilir',
    (tester) async {
      final api = _Api();
      final repository = LocalMealRepository.withStore(_ManualMealStore());
      await _open(
        tester,
        api,
        _Picker(),
        meals: repository,
        now: () => DateTime(2026, 12, 21),
      );
      await _tap(tester, _label(_manual));
      await _tap(tester, _food('asure'));
      await _tap(
        tester,
        find.byKey(const ValueKey('candidate-food-manual-nutrition')),
      );
      final name = find.widgetWithText(TextFormField, 'Yemek veya ürün adı');
      expect(tester.widget<TextFormField>(name).controller!.text, 'Aşure');
      for (final label in [
        'Enerji (kcal)',
        'Protein (g)',
        'Toplam karbonhidrat (g)',
        'Yağ (g)',
        'Lif (g)',
      ]) {
        final field = find.widgetWithText(TextFormField, label);
        expect(tester.widget<TextFormField>(field).controller!.text, isEmpty);
      }
      await tester.enterText(name, 'Ev yapımı aşure');
      final amount = find.widgetWithText(TextFormField, 'Tüketilen miktar (g)');
      await tester.ensureVisible(amount);
      await tester.enterText(amount, '150');
      tester.testTextInput.hide();
      await tester.pumpAndSettle();
      await tester.ensureVisible(_label('Tüketimi hesapla'));
      await tester.pumpAndSettle();
      await tester.tap(_label('Tüketimi hesapla'));
      await tester.pumpAndSettle();
      expect(await repository.readRecords(), isEmpty);
      expect(_label('Protein: Veri yok'), findsOneWidget);
      await tester.ensureVisible(_label('Öğünü kaydet'));
      await tester.pumpAndSettle();
      await tester.tap(_label('Öğünü kaydet'));
      await tester.pumpAndSettle();
      await _tap(tester, _label('Vazgeç'));
      expect(await repository.readRecords(), isEmpty);
      await tester.ensureVisible(_label('Öğünü kaydet'));
      await tester.pumpAndSettle();
      await tester.tap(_label('Öğünü kaydet'));
      await tester.pumpAndSettle();
      await _tap(tester, _label('Onayla ve kaydet'));
      final records = await repository.readRecords();
      expect(records, hasLength(1));
      final meal = records.single as ManualMealEntry;
      expect(meal.productName, 'Ev yapımı aşure');
      expect(meal.sourceType, MealSourceType.userEntered);
      expect(meal.nutrients.energyKcal, isNull);
      expect(meal.nutrients.proteinG, isNull);
      expect(api.calculationRequests, isEmpty);
    },
  );

  testWidgets(
    'Analiz önerisinden onaylanan profilsiz yemek manuel forma aktarılır',
    (tester) async {
      final api = _Api(
        analysisReply: () async => _json(_predicted(foodName: 'asure')),
      );
      await _open(tester, api, _Picker());
      await _choosePhoto(tester);
      await _analyze(tester);
      await _tap(tester, _label(_suggestions));
      await _tap(tester, _food('asure'));
      await _tap(tester, _label(_confirm));
      expect(_label(_missingProfile), findsOneWidget);
      await _tap(
        tester,
        find.byKey(const ValueKey('confirmed-food-manual-nutrition')),
      );
      final name = find.widgetWithText(TextFormField, 'Yemek veya ürün adı');
      expect(tester.widget<TextFormField>(name).controller!.text, 'Aşure');
      expect(api.calculationRequests, isEmpty);
    },
  );
  testWidgets(
    'Katalog yalnızca eylemle yüklenir ve oturumda tekrar kullanılır',
    (tester) async {
      final pending = Completer<http.Response>();
      final api = _Api(catalogReply: () => pending.future);
      await _open(tester, api, _Picker());
      expect(api.catalogCalls, 0);
      expect(api.analysisCalls, 0);
      await _tap(tester, _label(_manual), settle: false);
      expect(_label(_loading), findsOneWidget);
      final button = find.ancestor(
        of: _label(_manual),
        matching: find.byType(OutlinedButton),
      );
      expect(tester.widget<OutlinedButton>(button).onPressed, isNull);
      await tester.tap(button, warnIfMissed: false);
      await tester.pump();
      expect(api.catalogCalls, 1);

      pending.complete(_json(_catalog()));
      await tester.pumpAndSettle();
      expect(_food('asure'), findsOneWidget);
      expect(_food('baklava'), findsOneWidget);
      expect(_label(_approved), findsNothing);
      await _tap(tester, _label(_cancel));
      await _tab(tester, 'Sohbet');
      await _tab(tester, 'Analiz');
      expect(api.catalogCalls, 1);
      await _tap(tester, _label(_manual));
      expect(api.catalogCalls, 1);
      expect(api.analysisCalls, 0);
    },
  );

  testWidgets('Türkçe adla arama, boş sonuç ve profilsiz yemeğin açık onayı', (
    tester,
  ) async {
    final api = _Api();
    await _open(tester, api, _Picker());
    await _tap(tester, _label(_manual));
    await tester.ensureVisible(_search);
    await tester.enterText(_search, 'bilinmeyen');
    await tester.pumpAndSettle();
    expect(_label('Aramanıza uygun yemek bulunamadı.'), findsOneWidget);
    await tester.enterText(_search, 'AŞURE');
    await tester.pumpAndSettle();
    expect(_food('baklava'), findsNothing);
    expect(_food('asure'), findsOneWidget);
    await _tap(tester, _food('asure'));
    expect(_label(_approved), findsNothing);
    expect(_label('Seçilen yemek: Aşure'), findsOneWidget);
    await _tap(tester, _label(_confirm));
    expect(_label(_approved), findsOneWidget);
    expect(_label('Kullanıcı tarafından onaylandı.'), findsOneWidget);
    expect(_label(_missingProfile), findsOneWidget);
    expect(find.textContaining('kcal'), findsNothing);
    expect(find.byType(TextFormField), findsNothing);
    expect(api.analysisCalls, 0);
  });

  testWidgets(
    'Model önerisi tam model_class ile eşleşir, orijinal analiz değişmez',
    (tester) async {
      final catalog = _catalog()
        ..['foods'] = [_asure(), _baklava()..['food_id'] = 'baklava_katalog'];
      final api = _Api(catalogReply: () async => _json(catalog));
      await _open(tester, api, _Picker());
      await _choosePhoto(tester);
      await _analyze(tester);
      expect(_label('Model tahmini: Baklava'), findsOneWidget);
      expect(_label('Model puanı: %93,00'), findsOneWidget);
      expect(_label(_approved), findsNothing);
      expect(api.catalogCalls, 0);
      await _tap(tester, _label(_suggestions));
      expect(_food('baklava_katalog'), findsOneWidget);
      expect(_food('asure'), findsNothing);
      await _tap(tester, _food('baklava_katalog'));
      expect(_label(_approved), findsNothing);
      await _tap(tester, _label(_confirm));
      expect(_label('Doğrulanmış besin profili mevcut.'), findsOneWidget);
      await _tap(tester, _label('Yemeği değiştir'));
      await _tap(tester, _food('asure'));
      await _tap(tester, _label(_cancel));
      expect(_label('Doğrulanmış besin profili mevcut.'), findsOneWidget);
      await _tap(tester, _label('Yemeği değiştir'));
      await _tap(tester, _food('asure'));
      await _tap(tester, _label(_confirm));
      expect(_label(_missingProfile), findsOneWidget);
      expect(_label('Model tahmini: Baklava'), findsOneWidget);
      expect(api.catalogCalls, 1);
    },
  );

  testWidgets('Katalog yazım farklarını arar ve tarif seçeneklerini ayırır', (
    tester,
  ) async {
    final sarma = _asure()
      ..['food_id'] = 'sarma'
      ..['model_class'] = 'yaprak_sarma'
      ..['name_tr'] = 'Yaprak Sarma'
      ..['name_en'] = 'Stuffed grape leaves'
      ..['aliases'] = ['Stuffed vine leaves'];
    final hamburger = _asure()
      ..['food_id'] = 'hamburger'
      ..['model_class'] = null
      ..['name_tr'] = 'Hamburger'
      ..['name_en'] = 'Hamburger'
      ..['aliases'] = <String>[];
    final cheeseburger = _asure()
      ..['food_id'] = 'cheeseburger'
      ..['model_class'] = null
      ..['name_tr'] = 'Peynirli hamburger'
      ..['name_en'] = 'Cheeseburger'
      ..['aliases'] = <String>[];
    final pepperoni = _asure()
      ..['food_id'] = 'pepperoni'
      ..['model_class'] = null
      ..['name_tr'] = 'Pepperonili pizza'
      ..['name_en'] = 'Pepperoni pizza'
      ..['aliases'] = ['Peperonlu pizza'];
    final catalog = _catalog()
      ..['foods'] = [cheeseburger, hamburger, sarma, _asure(), pepperoni];
    await _open(
      tester,
      _Api(catalogReply: () async => _json(catalog)),
      _Picker(),
    );
    await _tap(tester, _label(_manual));
    await tester.ensureVisible(_search);

    for (final (query, expected) in [
      ('ASURE', 'asure'),
      ('AS\u0327URE', 'asure'),
      ('NOAH’S  PUDDING', 'asure'),
      ('STUFFED_vine–leaves', 'sarma'),
      ('Peperonlu   pizza', 'pepperoni'),
    ]) {
      await tester.enterText(_search, query);
      await tester.pumpAndSettle();
      expect(_food(expected), findsOneWidget, reason: query);
      expect(_label(_approved), findsNothing);
    }

    await tester.enterText(_search, 'hamburger');
    await tester.pumpAndSettle();
    expect(
      tester.getTopLeft(_food('hamburger')).dy,
      lessThan(tester.getTopLeft(_food('cheeseburger')).dy),
    );
    expect(_label(_approved), findsNothing);
    for (final query in ['Sucuklu pizza', 'Caesar Salatası', 'Fried Potatoes']) {
      await tester.enterText(_search, query);
      await tester.pumpAndSettle();
      expect(_label('Aramanıza uygun yemek bulunamadı.'), findsOneWidget);
    }
  });

  for (final source in ['ollama', 'hybrid']) {
    testWidgets('$source kaynağı tek başına yemek kimliği oluşturmaz', (
      tester,
    ) async {
      final api = _Api(
        analysisReply: () async => _json(
          _predicted(source: source, foodName: 'baklava', measured: false),
        ),
      );
      await _open(tester, api, _Picker());
      await _choosePhoto(tester);
      await _analyze(tester);
      expect(_label('Model tahmini: Baklava'), findsOneWidget);
      expect(_label(_suggestions), findsNothing);
      expect(_label(_manual), findsOneWidget);
      expect(_label(_approved), findsNothing);
      expect(api.catalogCalls, 0);
    });
  }

  testWidgets(
    'Açık uçlu tahmin ayrı kalır ve modelden bağımsız yemek seçilir',
    (tester) async {
      final independent = _asure()
        ..['food_id'] = 'pilot'
        ..['model_class'] = null
        ..['name_tr'] = 'Ispanaklı deneme yemeği'
        ..['name_en'] = 'Spinach test dish'
        ..['aliases'] = ['Yeşil örnek', 'Ortak ad'];
      final api = _Api(
        analysisReply: () async => _json(
          _predicted(
            source: 'hybrid',
            foodName: 'Pepperoni Pizza',
            displayName: 'Pepperoni Pizza',
            measured: false,
          ),
        ),
        catalogReply: () async => _json(
          _catalog()
            ..['foods'] = [
              _asure()..['aliases'] = ['Ortak ad'],
              independent,
            ],
        ),
      );
      await _open(tester, api, _Picker());
      await _choosePhoto(tester);
      await _analyze(tester);
      expect(_label('Pepperoni Pizza'), findsOneWidget);
      expect(find.textContaining('Model puanı:'), findsNothing);
      expect(_label(_suggestions), findsNothing);
      expect(api.catalogCalls, 0);
      await _tap(tester, _label('Katalogda ara'));
      expect(tester.widget<TextFormField>(_search).initialValue, 'Pepperoni Pizza');
      expect(
        find.textContaining('Bu yemek adı katalogda bulunamadı.'),
        findsOneWidget,
      );
      expect(_label('Aramanıza uygun yemek bulunamadı.'), findsOneWidget);
      expect(_profilePicker, findsNothing);
      await tester.ensureVisible(_search);
      await tester.enterText(_search, 'ORTAK AD');
      await tester.pumpAndSettle();
      expect(_food('asure'), findsOneWidget);
      expect(_food('pilot'), findsOneWidget);
      expect(_label(_approved), findsNothing);
      for (final query in ['SPINACH', 'YEŞİL ÖRNEK', 'ISPANAKLI']) {
        await tester.enterText(_search, query);
        await tester.pumpAndSettle();
        expect(_food('asure'), findsNothing);
        expect(_food('pilot'), findsOneWidget);
        expect(_label(_approved), findsNothing);
      }
      await _tap(tester, _food('pilot'));
      expect(_label(_approved), findsNothing);
      await _tap(tester, _label(_confirm));
      expect(_label(_approved), findsOneWidget);
      expect(_label(_missingProfile), findsOneWidget);
      expect(find.byType(TextFormField), findsNothing);
      expect(_label('Pepperoni Pizza'), findsOneWidget);
    },
  );

  testWidgets('İçecek adayı profil ve gramajın açık onayını gerektirir', (
    tester,
  ) async {
    const selected = 'Şekersiz soğuk siyah çay';
    final tea = _baklava()
      ..['food_id'] = 'siyah_cay'
      ..['model_class'] = null
      ..['name_tr'] = 'Siyah çay'
      ..['name_en'] = 'Black tea'
      ..['profiles'] = [
        _profile()
          ..['profile_id'] = 'siyah_cay_fndds_92308020'
          ..['name_tr'] = selected,
        _profile()
          ..['profile_id'] = 'siyah_cay_fndds_92308000'
          ..['name_tr'] = 'Şekerli soğuk siyah çay',
      ];
    final api = _Api(
      analysisReply: () async => _json({
        'status': 'uncertain',
        'source': 'hybrid',
        'unverified_ollama_candidate': 'Black tea',
      }),
      catalogReply: () async => _json(_catalog()..['foods'] = [tea]),
    );
    await _open(tester, api, _Picker());
    await _choosePhoto(tester);
    await _analyze(tester);
    await _tap(tester, _label('Katalogda ara'));
    expect(_profilePicker, findsNothing);
    await _tap(tester, _food('siyah_cay'));
    expect(_profilePicker, findsNothing);
    await _tap(tester, _label(_confirm));
    expect(_portionField, findsNothing);
    await _selectProfile(tester, selected);
    await _enterPortion(tester, '150 ml');
    expect(_approvalWidget(tester).onChanged, isNull);
    await _enterPortion(tester, '150');
    expect(_ready, findsNothing);
    await _tap(tester, _approval);
    expect(_label('Hesaplama için hazır: $selected · 150 g'), findsOneWidget);
    expect(api.calculationRequests, isEmpty);
  });

  testWidgets('Belirsiz pizza adayı aramayı açar ve onay gerektirir', (
    tester,
  ) async {
    final pizza = _baklava()
      ..['food_id'] = 'pepperonili_pizza'
      ..['model_class'] = null
      ..['name_tr'] = 'Pepperonili pizza'
      ..['name_en'] = 'Pepperoni pizza'
      ..['profiles'] = [
        _profile()
          ..['profile_id'] = 'pizza_ince'
          ..['name_tr'] = 'İnce hamurlu pizza',
        _profile()
          ..['profile_id'] = 'pizza_orta'
          ..['name_tr'] = 'Orta kalınlıkta pizza',
      ];
    final api = _Api(
      analysisReply: () async => _json({
        'status': 'uncertain',
        'source': 'hybrid',
        'unverified_ollama_candidate': 'Pepperoni Pizza',
      }),
      catalogReply: () async => _json(_catalog()..['foods'] = [pizza, _asure()]),
    );
    await _open(tester, api, _Picker());
    await _choosePhoto(tester);
    await _analyze(tester);
    expect(_label('Sonuç belirsiz'), findsOneWidget);
    expect(_label('Görsel yapay zekâ önerisi: Pepperoni Pizza'), findsOneWidget);
    expect(find.textContaining('Model puanı:'), findsNothing);
    expect(api.catalogCalls, 0);
    await _tap(tester, _label('Katalogda ara'));
    expect(
      tester.widget<TextFormField>(_search).initialValue,
      'Pepperoni Pizza',
    );
    expect(_food('pepperonili_pizza'), findsOneWidget);
    expect(_label(_approved), findsNothing);
    expect(_profilePicker, findsNothing);
    await tester.ensureVisible(_search);
    await tester.enterText(_search, 'Eşleşmeyen yemek');
    await tester.pumpAndSettle();
    expect(_label('Aramanıza uygun yemek bulunamadı.'), findsOneWidget);
    await tester.enterText(_search, 'pepperoni');
    await tester.pumpAndSettle();
    await _tap(tester, _food('pepperonili_pizza'));
    expect(_profilePicker, findsNothing);
    await _tap(tester, _label(_confirm));
    expect(_label(_approved), findsOneWidget);
    expect(_portionField, findsNothing);
    await _tap(tester, _profilePicker);
    expect(_label('İnce hamurlu pizza').last, findsOneWidget);
    await _tap(tester, _label('Orta kalınlıkta pizza').last);
    expect(_portionInput(tester), isEmpty);
    expect(_approvalWidget(tester).onChanged, isNull);
  });

  for (final response in <Json>[
    {'status': 'uncertain', 'source': 'hybrid'},
    {'status': 'uncertain', 'source': 'hybrid', 'unverified_ollama_candidate': 25},
    {'status': 'not_food', 'source': 'hybrid', 'unverified_ollama_candidate': 'Pizza'},
    {'status': 'error', 'source': 'hybrid', 'unverified_ollama_candidate': 'Pizza'},
  ]) {
    testWidgets('Uygun olmayan aday arama eylemi üretmez: $response', (
      tester,
    ) async {
      final api = _Api(analysisReply: () async => _json(response));
      await _open(tester, api, _Picker());
      await _choosePhoto(tester);
      await _analyze(tester);
      expect(_label('Katalogda ara'), findsNothing);
      expect(_label(_manual), findsOneWidget);
    });
  }

  testWidgets(
    'Görünen ad ve eksik ya da geçersiz Top-3 kodu katalog kimliği olmaz',
    (tester) async {
      final api = _Api(
        analysisReply: () async => _json(
          _predicted(
            foodName: 'BAKLAVA',
            displayName: 'baklava',
            top3: [
              {'display_name': 'baklava', 'confidence': 0.8},
              {
                'class_name': 'BAKLAVA',
                'display_name': 'Baklava',
                'confidence': 0.7,
              },
              {
                'class_name': 'asure',
                'display_name': 'Aşure',
                'confidence': 0.6,
              },
            ],
          ),
        ),
      );
      await _open(tester, api, _Picker());
      await _choosePhoto(tester);
      await _analyze(tester);
      expect(_label('İlk üç tahmin'), findsOneWidget);
      await _tap(tester, _label(_suggestions));
      expect(_food('baklava'), findsNothing);
      expect(_food('asure'), findsOneWidget);
    },
  );

  testWidgets(
    'Hibrit tahminde ölçülmüş puan ve Top-1 birlikte ana sınıfı destekler',
    (tester) async {
      final api = _Api(
        analysisReply: () async => _json(
          _predicted(
            source: 'hybrid',
            top3: [
              {
                'rank': 1,
                'class_name': 'baklava',
                'display_name': 'Baklava',
                'confidence': 0.93,
              },
            ],
          ),
        ),
      );
      await _open(tester, api, _Picker());
      await _choosePhoto(tester);
      await _analyze(tester);
      await _tap(tester, _label(_suggestions));
      expect(_food('baklava'), findsOneWidget);
      expect(_label(_approved), findsNothing);
    },
  );

  for (final (status, title) in [
    ('uncertain', 'Sonuç belirsiz'),
    ('not_food', 'Yemek algılanmadı'),
    ('error', 'Analiz gerçekleştirilemedi'),
  ]) {
    testWidgets('$status kartı ve bağımsız manuel seçim korunur', (
      tester,
    ) async {
      final api = _Api(
        analysisReply: () async => _json({
          ..._predicted(
            top3: [
              {'class_name': 'baklava', 'confidence': 0.9},
            ],
          ),
          'status': status,
        }),
      );
      await _open(tester, api, _Picker());
      await _choosePhoto(tester);
      await _analyze(tester);
      expect(_label(title), findsOneWidget);
      expect(_label(_suggestions), findsNothing);
      expect(_label('İlk üç tahmin'), findsNothing);
      expect(_label('Model tahmini: Baklava'), findsNothing);
      await _manualSelect(tester, 'asure');
      expect(_label(title), findsOneWidget);
      expect(_label(_approved), findsOneWidget);
    });
  }

  testWidgets('Katalog hatası analizi korur ve yeniden deneme çalışır', (
    tester,
  ) async {
    var requests = 0;
    final api = _Api(
      catalogReply: () async => ++requests == 1
          ? _json({
              'detail': {
                'code': 'nutrition_catalog_unavailable',
                'message': 'internal',
              },
            }, 500)
          : _json(_catalog()),
    );
    await _open(tester, api, _Picker());
    await _choosePhoto(tester);
    await _analyze(tester);
    await _tap(tester, _label(_manual));
    expect(_label('Besin kataloğuna şu anda erişilemiyor.'), findsOneWidget);
    expect(_label('Model tahmini: Baklava'), findsOneWidget);
    await _tap(tester, _label('Kataloğu tekrar dene'));
    expect(_food('baklava'), findsOneWidget);
    expect(api.catalogCalls, 2);
  });

  testWidgets(
    'Galeri iptali onayı korur, yeni fotoğraf ve analiz onayı temizler',
    (tester) async {
      final api = _Api();
      final picker = _Picker();
      await _open(tester, api, picker);
      await _choosePhoto(tester);
      await _manualSelect(tester, 'asure');
      picker.cancelNext = true;
      await _choosePhoto(tester);
      expect(_label(_approved), findsOneWidget);
      await _choosePhoto(tester);
      expect(_label(_approved), findsNothing);
      await _manualSelect(tester, 'asure');
      await _analyze(tester);
      expect(_label(_approved), findsNothing);
      expect(_label('Model tahmini: Baklava'), findsOneWidget);
    },
  );

  testWidgets('Fotoğraf değişirse geciken katalog yanıtı eski seçimi açmaz', (
    tester,
  ) async {
    final pending = Completer<http.Response>();
    final api = _Api(catalogReply: () => pending.future);
    await _open(tester, api, _Picker());
    await _tap(tester, _label(_manual), settle: false);
    await _tap(tester, _label('Galeriden Fotoğraf Seç'), settle: false);
    expect(_label(_loading), findsNothing);
    pending.complete(_json(_catalog()));
    await tester.pumpAndSettle();
    expect(_label('Yemek kataloğu'), findsNothing);
    expect(_label(_approved), findsNothing);
    await _manualSelect(tester, 'asure');
    expect(api.catalogCalls, 1);
  });

  testWidgets(
    'Eski istemci yanıtı yeni istemcinin kataloğunu ve onayını değiştirmez',
    (tester) async {
      final pending = Completer<http.Response>();
      final oldApi = _Api(catalogReply: () => pending.future);
      final newApi = _Api(
        catalogReply: () async => _json(_catalog()..['foods'] = [_asure()]),
      );
      final picker = _Picker();
      await _open(tester, oldApi, picker);
      await _tap(tester, _label(_manual), settle: false);
      await tester.pumpWidget(_app(newApi, picker));
      await tester.pumpAndSettle();
      await _manualSelect(tester, 'asure');
      pending.complete(_json(_catalog()));
      await tester.pumpAndSettle();
      expect(_label(_missingProfile), findsOneWidget);
      await _tap(tester, _label(_manual));
      expect(_food('baklava'), findsNothing);
      expect(newApi.catalogCalls, 1);
    },
  );

  testWidgets('Dar ekranda uzun katalog ve Türkçe I araması çalışır', (
    tester,
  ) async {
    tester.view.devicePixelRatio = 1;
    tester.view.physicalSize = const Size(360, 640);
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    final catalog = _catalog()
      ..['foods'] = [
        _asure(),
        _baklava(),
        for (var i = 0; i < 22; i++)
          {
            ..._asure(),
            'food_id': 'food_$i',
            'model_class': 'food_$i',
            'name_tr': 'Uzun isme sahip örnek yemek $i',
          },
        {
          ..._asure(),
          'food_id': 'ispanak',
          'model_class': 'ispanak',
          'name_tr': 'Ispanak',
        },
      ];
    final api = _Api(catalogReply: () async => _json(catalog));
    await _open(tester, api, _Picker());
    await _tap(tester, _label(_manual));
    await tester.ensureVisible(_search);
    await tester.enterText(_search, 'ıspanak');
    await tester.pumpAndSettle();
    expect(_food('ispanak'), findsOneWidget);
    await _tap(tester, _food('ispanak'));
    await _tap(tester, _label(_confirm));
    expect(_label('Ispanak'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets(
    'Widget kapatıldıktan sonra gelen katalog yanıtı setState çağırmaz',
    (tester) async {
      final pending = Completer<http.Response>();
      final api = _Api(catalogReply: () => pending.future);
      await _open(tester, api, _Picker());
      await _tap(tester, _label(_manual), settle: false);
      await tester.pumpWidget(const SizedBox.shrink());
      pending.complete(_json(_catalog()));
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
    },
  );

  _portionDraftTests();
  _calculationTests();
  _mealSaveTests();
  _nutritionSafetyTests();
  _integrationRegressionTests();
  _analysisPresentationTests();
}

void _analysisPresentationTests() {
  for (final (width, scale) in [
    for (final width in [320.0, 360.0, 390.0, 430.0, 768.0, 1120.0, 1920.0])
      for (final scale in [1.0, 2.0]) (width, scale),
  ]) {
    testWidgets('analiz yerleşimi: genişlik $width / metin ölçeği $scale', (
      tester,
    ) async {
      tester.view.devicePixelRatio = 1;
      tester.view.physicalSize = Size(width, 760);
      tester.platformDispatcher.textScaleFactorTestValue = scale;
      addTearDown(tester.view.resetDevicePixelRatio);
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
      const food = 'Fıstıklı ve cevizli yöresel el açması şerbetli baklava';
      const profile =
          'Antep fıstığı ve cevizle hazırlanmış geleneksel porsiyon için örnek kaynak profili';
      final api = _Api(
        catalogReply: () async => _json(_catalog()..['foods'] = [
          _baklava()
            ..['name_tr'] = food
            ..['profiles'] = [_profile()..['name_tr'] = profile],
        ]),
        calculationReply: (request) async => _json(_calculated(request)
          ..['food_name_tr'] = food
          ..['profile_name_tr'] = profile),
      );
      final meals = _MealRepositorySpy();
      await _open(
        tester,
        api,
        _Picker(),
        meals: meals,
        now: () => DateTime(2026, 12, 21, 13),
      );
      final photo = find.byKey(const ValueKey('analysis-photo-card'));
      expect(tester.getSize(photo).width, lessThanOrEqualTo(768));
      final center = tester.getCenter(photo);
      expect(center.dx, closeTo(width / 2, 1));
      expect(find.text('Henüz fotoğraf seçilmedi'), findsOneWidget);
      expect(find.text('Besin değerleri sonucu'), findsNothing);
      Future<void> tapLaidOut(Finder finder) async {
        await tester.ensureVisible(finder);
        await tester.pump();
        await tester.tap(finder);
        await tester.pumpAndSettle();
      }
      await tapLaidOut(_label(_manual));
      await tapLaidOut(_food('baklava'));
      expect(tester.widget<ListTile>(_food('baklava')).selected, isTrue);
      expect(find.bySemanticsLabel(RegExp('Seçili yemek')), findsWidgets);
      await tapLaidOut(_label(_confirm));
      expect(find.text(food), findsOneWidget);
      await tapLaidOut(_profilePicker);
      await tapLaidOut(find.text(profile).last);
      await _enterPortion(tester, '150');
      await tapLaidOut(_approval);
      await tapLaidOut(_label(_calculateLabel));
      expect(_resultLabel(food), findsOneWidget);
      expect(_resultLabel(profile), findsOneWidget);
      expect(_resultLabel('Enerji: 660 kcal'), findsOneWidget);
      expect(_resultLabel('Kullanılabilir karbonhidrat: Veri yok'), findsOneWidget);
      await tapLaidOut(_resultLabel('100 g referans değerleri'));
      expect(_resultLabel('Enerji: 440 kcal'), findsOneWidget);
      expect(
        tester.getTopLeft(_resultLabel('Enerji: 440 kcal')).dx,
        closeTo(tester.getTopLeft(_resultLabel('Tahmini besin değerleri')).dx, 1),
      );
      expect(find.text('Öğünü kaydet'), findsOneWidget);
      await tapLaidOut(_label('Öğünü kaydet'));
      final dialog = find.byType(MealSaveDialog);
      Finder inDialog(String text) =>
          find.descendant(of: dialog, matching: _label(text));
      expect(inDialog('Yemek: $food'), findsOneWidget);
      expect(inDialog('Besin profili: $profile'), findsOneWidget);
      expect(inDialog('Porsiyon: 150 g'), findsOneWidget);
      const dayLabel = 'Tüketim tarihi: 21 Aralık 2026';
      await tapLaidOut(inDialog(dayLabel));
      final picker = find.byType(DatePickerDialog);
      expect(picker, findsOneWidget);
      final strings = MaterialLocalizations.of(tester.element(picker));
      expect(strings.firstDayOfWeekIndex, 1);
      expect(find.textContaining('Aralık 2026'), findsWidgets);
      await tapLaidOut(find.byTooltip(strings.inputDateModeButtonLabel));
      tester.view.viewInsets = const FakeViewPadding(bottom: 200);
      addTearDown(tester.view.resetViewInsets);
      await tester.pumpAndSettle();
      final input = find.descendant(of: picker, matching: find.byType(TextField));
      final select = find.descendant(of: picker, matching: _label('Seç'));
      expect(
        tester.widget<TextField>(input).decoration?.hintText,
        'gg.aa.yyyy',
      );
      await tester.enterText(input, '12/20/2026');
      await tapLaidOut(select);
      expect(find.text('Geçersiz biçim.'), findsOneWidget);
      await tester.enterText(input, '20.12.2026');
      await tapLaidOut(select);
      tester.view.resetViewInsets();
      await tester.pumpAndSettle();
      expect(inDialog('Tüketim tarihi: 20 Aralık 2026'), findsOneWidget);
      await tapLaidOut(inDialog('Kaydet'));
      expect(meals.saved.single.consumedOnLocal, '2026-12-20');
      expect(meals.saved.single.mealCategory, isNull);
      expect(tester.takeException(), isNull);
    });
  }
}

const _portionApproval = 'Seçtiğim besin profilini ve gramajı onaylıyorum.';
const _portionError = '0,01 ile 10.000 g arasında geçerli bir sayı girin.';
const _baklavaProfileName = 'Karışık kuruyemişli baklava (USDA referansı)';
const _variantName = 'Ölçülü tereyağlı baklava varyantı';
const _otherProfileName = 'Pirinçli yaprak sarma referansı';
final _profilePicker = find.byKey(const ValueKey('nutrition-profile-picker'));
final _portionField = find.widgetWithText(
  TextFormField,
  'Porsiyon ağırlığı (g)',
);
final _approval = find.widgetWithText(CheckboxListTile, _portionApproval);
final _ready = find.textContaining('Hesaplama için hazır:');

CheckboxListTile _approvalWidget(WidgetTester tester) =>
    tester.widget<CheckboxListTile>(_approval);

String _portionInput(WidgetTester tester) => tester
    .widget<EditableText>(
      find.descendant(of: _portionField, matching: find.byType(EditableText)),
    )
    .controller
    .text;

Future<void> _selectProfile(
  WidgetTester tester, [
  String name = _baklavaProfileName,
]) async {
  await _tap(tester, _profilePicker);
  await _tap(tester, find.text(name).last);
}

Future<void> _enterPortion(WidgetTester tester, String value) async {
  await tester.ensureVisible(_portionField);
  await tester.enterText(_portionField, value);
  await tester.pumpAndSettle();
}

Future<void> _approveDraft(
  WidgetTester tester, {
  String grams = '150,5',
}) async {
  await _manualSelect(tester, 'baklava');
  await _selectProfile(tester);
  await _enterPortion(tester, grams);
  await _tap(tester, _approval);
  expect(_ready, findsOneWidget);
}

void _portionDraftTests() {
  group('7.5 profil ve gramaj taslağı', () {
    testWidgets(
      'tahmin ve geçici aday profil açmaz, tek profil kendiliğinden seçilmez',
      (tester) async {
        final api = _Api();
        await _open(tester, api, _Picker());
        await _choosePhoto(tester);
        await _analyze(tester);
        expect(_profilePicker, findsNothing);
        await _tap(tester, _label(_suggestions));
        await _tap(tester, _food('baklava'));
        expect(_profilePicker, findsNothing);
        await _tap(tester, _label(_confirm));
        expect(_profilePicker, findsOneWidget);
        expect(_label('Besin profili seç'), findsOneWidget);
        expect(_portionField, findsNothing);
        expect(_approvalWidget(tester).onChanged, isNull);
        expect(_approvalWidget(tester).value, isFalse);
        await _selectProfile(tester);
        expect(_portionInput(tester), isEmpty);
        expect(tester.widget<TextFormField>(_portionField).initialValue, '');
        expect(_label('Örnek: 150'), findsOneWidget);
        expect(_approvalWidget(tester).onChanged, isNull);
        expect(_label('Genel referans profili'), findsOneWidget);
        expect(
          _label('Hazırlanış: ${_details()['preparation']}'),
          findsOneWidget,
        );
        expect(
          _label('Sınırlamalar: ${_details()['limitations']}'),
          findsOneWidget,
        );
        expect(_label('Kaynak: ${_source()['attribution']}'), findsOneWidget);
      },
    );

    testWidgets('geçerli gramajlar açık onaya kadar istek hazırlamaz', (
      tester,
    ) async {
      final api = _Api();
      await _open(tester, api, _Picker());
      await _manualSelect(tester, 'baklava');
      await _selectProfile(tester);
      for (final (input, visible) in [
        ('150', '150'),
        ('150,5', '150,5'),
        ('150.5', '150,5'),
        (' 0,01 ', '0,01'),
        ('0.01', '0,01'),
        ('10000', '10000'),
      ]) {
        await _enterPortion(tester, input);
        expect(_portionInput(tester), input);
        expect(_approvalWidget(tester).onChanged, isNotNull);
        expect(_approvalWidget(tester).value, isFalse);
        expect(_ready, findsNothing);
        await _tap(tester, _approval);
        expect(_approvalWidget(tester).value, isTrue);
        expect(
          find.byKey(const ValueKey('nutrition-ready-baklava_usda_mixed_nuts')),
          findsOneWidget,
        );
        expect(
          _label('Hesaplama için hazır: $_baklavaProfileName · $visible g'),
          findsOneWidget,
        );
      }
      await _tap(tester, _approval);
      expect(_ready, findsNothing);
      expect(find.textContaining('kcal'), findsNothing);
      expect(api.catalogCalls, 1);
      expect(api.analysisCalls, 0);
    });

    testWidgets('geçersiz metin değişmeden görünür ve onay verilemez', (
      tester,
    ) async {
      await _open(tester, _Api(), _Picker());
      await _manualSelect(tester, 'baklava');
      await _selectProfile(tester);
      for (final input in [
        '150g',
        '0',
        '-1',
        '0,009',
        '10000,01',
        '10001',
        'NaN',
        'Infinity',
        '1e3',
        '1,2.3',
        '1.000,50',
        '1,,5',
        '15.',
        '.5',
        '1 000',
        '',
      ]) {
        await _enterPortion(tester, input);
        expect(_portionInput(tester), input, reason: input);
        expect(_approvalWidget(tester).onChanged, isNull, reason: input);
        expect(_ready, findsNothing, reason: input);
        expect(
          _label(_portionError),
          input.isEmpty ? findsNothing : findsOneWidget,
          reason: input,
        );
      }
    });

    testWidgets(
      'başka profil veya yemek seçimi eski gramajı ve onayı temizler',
      (tester) async {
        final variant = _profile()
          ..['profile_id'] = 'baklava_butter_variant'
          ..['name_tr'] = _variantName
          ..['match_scope'] = 'specific_variant';
        final sarma = <String, Object?>{
          ..._asure(),
          'food_id': 'yaprak_sarma',
          'model_class': 'yaprak_sarma',
          'name_tr': 'Yaprak Sarma',
          'nutrition_available': true,
          'profiles': [
            _profile()
              ..['profile_id'] = 'sarma_fixture'
              ..['name_tr'] = _otherProfileName,
          ],
        };
        final catalog = _catalog()
          ..['foods'] = [
            _asure(),
            _baklava()..['profiles'] = [_profile(), variant],
            sarma,
          ];
        await _open(
          tester,
          _Api(catalogReply: () async => _json(catalog)),
          _Picker(),
        );
        await _approveDraft(tester);
        await _tap(tester, _profilePicker);
        expect(_label(_otherProfileName), findsNothing);
        await _tap(tester, _label(_variantName).last);
        expect(
          _label('Belirli bir hazırlanış veya tarif türüne ait profil'),
          findsOneWidget,
        );
        expect(_portionInput(tester), isEmpty);
        expect(_approvalWidget(tester).onChanged, isNull);
        expect(_ready, findsNothing);
        await _enterPortion(tester, '75');
        await _tap(tester, _approval);
        expect(
          find.byKey(const ValueKey('nutrition-ready-baklava_butter_variant')),
          findsOneWidget,
        );

        await _tap(tester, _label('Yemeği değiştir'));
        await _tap(tester, _food('asure'));
        await _tap(tester, _label(_confirm));
        expect(_label(_missingProfile), findsOneWidget);
        expect(_profilePicker, findsNothing);
        expect(_portionField, findsNothing);
        expect(_approval, findsNothing);
        expect(_ready, findsNothing);

        await _tap(tester, _label('Yemeği değiştir'));
        await _tap(tester, _food('yaprak_sarma'));
        await _tap(tester, _label(_confirm));
        await _selectProfile(tester, _otherProfileName);
        expect(_portionInput(tester), isEmpty);
        expect(_approvalWidget(tester).value, isFalse);
      },
    );

    testWidgets('gramaj düzenlemesi eski onayı kaldırır, profil seçili kalır', (
      tester,
    ) async {
      await _open(tester, _Api(), _Picker());
      await _approveDraft(tester, grams: '150');
      await _enterPortion(tester, '150g');
      expect(_approvalWidget(tester).onChanged, isNull);
      expect(_approvalWidget(tester).value, isFalse);
      expect(_ready, findsNothing);
      await _enterPortion(tester, '150');
      expect(_approvalWidget(tester).onChanged, isNotNull);
      expect(_approvalWidget(tester).value, isFalse);
      expect(_ready, findsNothing);
    });

    testWidgets(
      'manuel seçim ve galeri iptali ile sekme geçişi taslağı korur',
      (tester) async {
        final api = _Api();
        final picker = _Picker();
        await _open(tester, api, picker);
        await _approveDraft(tester);
        await _tap(tester, _label('Yemeği değiştir'));
        await _tap(tester, _food('asure'));
        await _tap(tester, _label(_cancel));
        expect(_ready, findsOneWidget);
        picker.cancelNext = true;
        await _choosePhoto(tester);
        expect(_ready, findsOneWidget);
        await _tab(tester, 'Sohbet');
        await _tab(tester, 'Analiz');
        expect(_portionInput(tester), '150,5');
        expect(_approvalWidget(tester).value, isTrue);
        expect(_ready, findsOneWidget);
        expect(api.catalogCalls, 1);
      },
    );

    testWidgets(
      'yeni fotoğraf, yeni analiz ve istemci değişimi taslağı temizler',
      (tester) async {
        final api = _Api();
        final picker = _Picker();
        await _open(tester, api, picker);
        await _approveDraft(tester);
        await _choosePhoto(tester);
        expect(_profilePicker, findsNothing);
        expect(_ready, findsNothing);
        await _approveDraft(tester);
        await _analyze(tester);
        expect(_profilePicker, findsNothing);
        expect(_ready, findsNothing);
        await _approveDraft(tester);
        final replacement = _Api();
        await tester.pumpWidget(_app(replacement, picker));
        await tester.pumpAndSettle();
        expect(_profilePicker, findsNothing);
        expect(_ready, findsNothing);
        expect(replacement.catalogCalls, 0);
        await _manualSelect(tester, 'baklava');
        await _selectProfile(tester);
        expect(_portionInput(tester), isEmpty);
        expect(_approvalWidget(tester).value, isFalse);
      },
    );

    testWidgets('dar ekranda uzun açıklamalar, klavye ve ekranın kapanması', (
      tester,
    ) async {
      tester.view.devicePixelRatio = 1;
      tester.view.physicalSize = const Size(360, 640);
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      addTearDown(tester.view.resetViewInsets);
      final longNote = List.filled(
        6,
        'Bu besin profili yalnızca belirtilen hazırlanış türünü temsil eder.',
      ).join(' ');
      final catalog = _catalog()
        ..['foods'] = [
          _baklava()..['profiles'] = [_profile()..['limitations'] = longNote],
        ];
      await _open(
        tester,
        _Api(catalogReply: () async => _json(catalog)),
        _Picker(),
      );
      await _manualSelect(tester, 'baklava');
      await _selectProfile(tester);
      tester.view.viewInsets = const FakeViewPadding(bottom: 240);
      await tester.pumpAndSettle();
      await _enterPortion(tester, '50');
      await _tap(tester, _approval);
      expect(_ready, findsOneWidget);
      expect(tester.takeException(), isNull);
      await tester.pumpWidget(const SizedBox.shrink());
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
    });
  });
}


const _calculateLabel = 'Besinleri Hesapla';
const _calcLoading = 'Besin değerleri hesaplanıyor…';
final _resultCard = find.byKey(const ValueKey('nutrition-calculation-result'));

Finder _resultLabel(String label) =>
    find.descendant(of: _resultCard, matching: _label(label));

FilledButton _calculateButton(WidgetTester tester) => tester
    .widget<FilledButton>(find.widgetWithText(FilledButton, _calculateLabel));

Future<void> _calculate(WidgetTester tester, {bool settle = true}) =>
    _tap(tester, _label(_calculateLabel), settle: settle);

Json _calculated(Json request) => {
  ..._details(),
  'profile_id': request['profile_id'],
  'food_id': 'baklava',
  'food_name_tr': 'Baklava',
  'food_name_en': 'Baklava',
  'profile_name_tr': _baklavaProfileName,
  'profile_name_en': 'Mixed-nut baklava (USDA reference)',
  'portion_g': request['portion_g'],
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
  'estimate_note': 'Gramaj kullanıcı girdisidir ve fotoğraftan ölçülmez.',
};

final class _MealRepositorySpy implements MealRepository {
  final attempts = <MealEntry>[];
  final saved = <MealEntry>[];
  Completer<void>? gate;
  bool failWrite = false;

  @override
  Future<void> save(MealEntry entry) async {
    attempts.add(entry);
    await gate?.future;
    if (failWrite) throw StateError('TEST_PRIVATE_ERROR');
    saved.add(entry);
  }

  @override
  Future<List<MealEntry>> readAll() async => throw UnimplementedError();

  @override
  Future<List<MealEntry>> readForDay(String day) async =>
      saved.where((entry) => entry.consumedOnLocal == day).toList();

  @override
  Future<void> delete(String entryId, {required bool confirmed}) async =>
      throw UnimplementedError();

  @override
  Future<void> clear({required bool confirmed}) async =>
      throw UnimplementedError();
}

void _mealSaveTests() {
  group('9.4 öğün kaydı', () {
    final saveButton = _label('Öğünü kaydet');
    final dialog = find.byType(MealSaveDialog);
    Finder dialogText(String text) =>
        find.descendant(of: dialog, matching: _label(text));

    _Api createApi() => _Api(
      calculationReply: (request) async => _json(_calculated(request)),
    );

    Future<void> openCalculated(
      WidgetTester tester,
      _Api api,
      _MealRepositorySpy meals,
    ) async {
      await _open(tester, api, _Picker(), meals: meals);
      await _approveDraft(tester, grams: '150');
      await _calculate(tester);
    }

    testWidgets('yalnız güncel başarılı hesaplama kaydedilebilir', (tester) async {
      final pending = Completer<http.Response>();
      final api = _Api(calculationReply: (_) => pending.future);
      final meals = _MealRepositorySpy();
      await _open(tester, api, _Picker(), meals: meals);
      await _choosePhoto(tester);
      await _analyze(tester);
      expect(saveButton, findsNothing);
      await _manualSelect(tester, 'asure');
      expect(saveButton, findsNothing);
      await _approveDraft(tester, grams: '150');
      expect(saveButton, findsNothing);
      await _calculate(tester, settle: false);
      expect(saveButton, findsNothing);
      pending.complete(_json(_calculated(api.calculationRequests.single)));
      await tester.pumpAndSettle();
      expect(tester.widget<FilledButton>(find.widgetWithText(FilledButton, 'Öğünü kaydet')).onPressed, isNotNull);
      await _enterPortion(tester, '151');
      expect(saveButton, findsNothing);
      expect(meals.attempts, isEmpty);
    });

    testWidgets('onay özeti gösterilir ve iptal veya kapatma yazmaz', (tester) async {
      final meals = _MealRepositorySpy();
      await openCalculated(tester, createApi(), meals);
      await _tap(tester, saveButton);
      expect(dialogText('Yemek: Baklava'), findsOneWidget);
      expect(dialogText('Besin profili: $_baklavaProfileName'), findsOneWidget);
      expect(dialogText('Porsiyon: 150 g'), findsOneWidget);
      expect(dialogText('Enerji: 660 kcal'), findsOneWidget);
      expect(dialogText('Belirtilmedi'), findsOneWidget);
      await _tap(tester, dialogText('İptal'));
      await _tap(tester, saveButton);
      await tester.tapAt(const Offset(4, 4));
      await tester.pumpAndSettle();
      expect(dialog, findsNothing);
      expect(meals.attempts, isEmpty);
    });

    testWidgets('profil olmadan porsiyonu, tarihi ve kategoriyi HTTP çağrısı olmadan kaydeder', (
      tester,
    ) async {
      final api = createApi();
      final meals = _MealRepositorySpy();
      await openCalculated(tester, api, meals);
      final calls = (api.catalogCalls, api.analysisCalls, api.calculationRequests.length);
      await _tap(tester, saveButton);
      await _tap(tester, find.textContaining('Tüketim tarihi:'));
      final picker = tester.widget<DatePickerDialog>(find.byType(DatePickerDialog));
      final today = DateUtils.dateOnly(DateTime.now());
      expect(picker.lastDate, today);
      final priorDay = DateTime(today.year, today.month, today.day - 1);
      final futureDay = DateTime(today.year, today.month, today.day + 1);
      final datePicker = find.byType(DatePickerDialog);
      final strings = MaterialLocalizations.of(tester.element(datePicker));
      await _tap(tester, find.byTooltip(strings.inputDateModeButtonLabel));
      final dateInput = find.descendant(of: datePicker, matching: find.byType(TextField));
      await tester.enterText(dateInput, strings.formatCompactDate(futureDay));
      await _tap(tester, _label('Seç'));
      expect(_label('Bugün veya geçmiş bir gün seç.'), findsOneWidget);
      await tester.enterText(dateInput, strings.formatCompactDate(priorDay));
      await _tap(tester, _label('Seç'));
      await _tap(tester, find.byType(DropdownButtonFormField<MealCategory?>));
      await _tap(tester, _label('Öğle yemeği').last);
      await _tap(tester, dialogText('Kaydet'));
      final entry = meals.saved.single;
      expect(entry.entryId, matches(r'^[0-9a-f]{32}$'));
      expect(entry.portionG, 150);
      expect(entry.profileId, 'baklava_usda_mixed_nuts');
      expect(entry.nutrients.energyKcal, 660);
      expect(entry.nutrients.proteinG, 9.870000000000001);
      expect(entry.nutrients.carbsAvailableG, isNull);
      expect(entry.consumedOnLocal, priorDay.toIso8601String().split('T').first);
      expect(entry.recordedAtUtc.isUtc, isTrue);
      expect(entry.mealCategory, MealCategory.lunch);
      expect((api.catalogCalls, api.analysisCalls, api.calculationRequests.length), calls);
      expect(_label('Öğün kaydedildi'), findsOneWidget);
      expect(saveButton, findsNothing);
    });

    testWidgets('çift gönderimi engeller ve aynı nesneyle yeniden dener', (tester) async {
      final meals = _MealRepositorySpy()
        ..failWrite = true
        ..gate = Completer<void>();
      await openCalculated(tester, createApi(), meals);
      await _tap(tester, saveButton);
      final confirm = dialogText('Kaydet');
      await tester.tap(confirm);
      await tester.tap(confirm, warnIfMissed: false);
      await tester.pumpAndSettle();
      expect(meals.attempts, hasLength(1));
      expect(_label('Öğün kaydediliyor…'), findsOneWidget);
      expect(_label('Öğün kaydedildi'), findsNothing);
      meals.gate!.complete();
      await tester.pumpAndSettle();
      expect(_label('Öğün kaydedilemedi. Tekrar deneyin.'), findsOneWidget);
      expect(find.textContaining('TEST_PRIVATE_ERROR'), findsNothing);
      meals.failWrite = false;
      await _tap(tester, _label('Tekrar dene'));
      expect(meals.attempts.last, same(meals.attempts.first));
      expect(meals.saved.single.mealCategory, isNull);
      await _tap(tester, _label('Başka porsiyon kaydet'));
      expect(dialogText('Başka porsiyonu kaydet'), findsOneWidget);
      await _tap(tester, dialogText('Kaydet'));
      expect(meals.saved, hasLength(2));
      expect(meals.saved.last.entryId, isNot(meals.saved.first.entryId));
    });

    testWidgets('onay penceresi açıkken sonuç geçersizleşirse yazmaz', (tester) async {
      final meals = _MealRepositorySpy();
      await openCalculated(tester, createApi(), meals);
      await _tap(tester, saveButton);
      await tester.pumpWidget(_app(createApi(), _Picker(), meals: meals));
      await tester.pumpAndSettle();
      await _tap(tester, dialogText('Kaydet'));
      expect(meals.attempts, isEmpty);
      expect(saveButton, findsNothing);
    });

    testWidgets('geciken eski yazma yeni sonucu kaydedilmiş göstermez', (tester) async {
      final meals = _MealRepositorySpy()..gate = Completer<void>();
      await openCalculated(tester, createApi(), meals);
      await _tap(tester, saveButton);
      await _tap(tester, dialogText('Kaydet'));
      await _enterPortion(tester, '180');
      await _tap(tester, _approval);
      await _calculate(tester);
      expect(saveButton, findsOneWidget);
      meals.gate!.complete();
      await tester.pumpAndSettle();
      expect(meals.saved.single.portionG, 150);
      expect(_label('Öğün kaydedildi'), findsNothing);
      expect(saveButton, findsOneWidget);
    });

    testWidgets('9.6 bugün kaydı özeti yeniler, geçmiş veya başarısız kayıt değiştirmez', (
      tester,
    ) async {
      final api = createApi();
      final meals = _MealRepositorySpy()..gate = Completer<void>();
      await _open(tester, api, _Picker(), meals: meals, now: () => DateTime(2026, 12, 21, 13));
      await _approveDraft(tester, grams: '150');
      await _calculate(tester);
      await _tap(tester, saveButton);
      await _tap(tester, dialogText('İptal'));
      await _tab(tester, 'Ana Sayfa');
      expect(_label('Öğün kaydedilmedi'), findsOneWidget);
      expect(meals.attempts, isEmpty);
      await _tab(tester, 'Analiz');
      await _tap(tester, saveButton);
      await _tap(tester, dialogText('Kaydet'));
      await _tab(tester, 'Ana Sayfa');
      expect(_label('Öğün kaydedilmedi'), findsOneWidget);
      meals.gate!.complete();
      await tester.pumpAndSettle();
      expect(_label('Kaydedilen öğün: 1'), findsOneWidget);
      expect(_label('Enerji: 660 kcal'), findsOneWidget);
      await _tab(tester, 'Analiz');
      await _tap(tester, _label('Başka porsiyon kaydet'));
      await _tap(tester, find.textContaining('Tüketim tarihi:'));
      final calendar = tester.widget<CalendarDatePicker>(find.byType(CalendarDatePicker));
      calendar.onDateChanged(DateTime(2026, 12, 20));
      await tester.pumpAndSettle();
      await _tap(tester, _label('Seç'));
      await _tap(tester, dialogText('Kaydet'));
      expect(meals.saved.last.consumedOnLocal, '2026-12-20');
      await _tab(tester, 'Ana Sayfa');
      expect(_label('Kaydedilen öğün: 1'), findsOneWidget);
      await _tab(tester, 'Analiz');
      meals.failWrite = true;
      await _tap(tester, _label('Başka porsiyon kaydet'));
      await _tap(tester, dialogText('Kaydet'));
      expect(_label('Öğün kaydedilemedi. Tekrar deneyin.'), findsOneWidget);
      await _tab(tester, 'Ana Sayfa');
      expect(_label('Kaydedilen öğün: 1'), findsOneWidget);
      expect(_label('Enerji: 660 kcal'), findsOneWidget);
      expect(api.calculationRequests, hasLength(1));
      expect(api.catalogCalls, 1);
      expect(api.analysisCalls, 0);
    });
  });
}

void _calculationTests() {
  group('7.6 besin hesabı', () {
    testWidgets('önkoşullar ve son onay tek başına POST başlatmaz', (
      tester,
    ) async {
      final api = _Api(
        calculationReply: (request) async => _json(_calculated(request)),
      );
      await _open(tester, api, _Picker());
      expect(_label(_calculateLabel), findsNothing);
      await _manualSelect(tester, 'asure');
      expect(_label(_calculateLabel), findsNothing);
      await _tap(tester, _label('Yemeği değiştir'));
      await _tap(tester, _food('baklava'));
      expect(_label(_calculateLabel), findsNothing);
      await _tap(tester, _label(_confirm));
      expect(_calculateButton(tester).onPressed, isNull);
      await _selectProfile(tester);
      await _enterPortion(tester, '10000,01');
      expect(_calculateButton(tester).onPressed, isNull);
      await _enterPortion(tester, '150,5');
      expect(_calculateButton(tester).onPressed, isNull);
      await _tap(tester, _approval);
      expect(_calculateButton(tester).onPressed, isNotNull);
      expect(api.calculationRequests, isEmpty);
      await _calculate(tester);
      expect(api.calculationRequests.single, {
        'profile_id': 'baklava_usda_mixed_nuts',
        'portion_g': 150.5,
        'confirmed': true,
      });
      expect(_resultLabel('Porsiyon: 150,5 g'), findsOneWidget);
    });

    testWidgets('porsiyon, 100 g referansı ve kaynak ayrı gösterilir', (
      tester,
    ) async {
      final api = _Api(
        calculationReply: (request) async => _json(_calculated(request)),
      );
      await _open(tester, api, _Picker());
      await _choosePhoto(tester);
      await _analyze(tester);
      await _approveDraft(tester, grams: '150');
      await _calculate(tester);
      for (final label in [
        'Tahmini besin değerleri',
        'Baklava',
        _baklavaProfileName,
        'Porsiyon: 150 g',
        'Enerji: 660 kcal',
        'Protein: 9,87 g',
        'Toplam karbonhidrat: 56,33 g',
        'Yağ: 44,01 g',
        'Lif: 3,75 g',
        'Kullanılabilir karbonhidrat: Veri yok',
        'Gramaj kullanıcı girdisidir ve fotoğraftan ölçülmez.',
      ]) {
        expect(_resultLabel(label), findsOneWidget, reason: label);
      }
      expect(_label('Model tahmini: Baklava'), findsOneWidget);
      expect(_resultLabel('Enerji: 440 kcal'), findsNothing);
      await _tap(tester, _resultLabel('100 g referans değerleri'));
      for (final label in [
        'Enerji: 440 kcal',
        'Protein: 6,58 g',
        'Toplam karbonhidrat: 37,55 g',
        'Yağ: 29,34 g',
        'Lif: 2,5 g',
      ]) {
        expect(_resultLabel(label), findsOneWidget);
      }
      await _tap(tester, _resultLabel('Kaynak ve tarif bilgileri'));
      for (final label in [
        _source()['attribution'] as String,
        'Kaynak kayıt kimliği: 53441110',
        'FNDDS kodu: 53441110',
        'FDC kimliği: 2708044',
        'Katalog sürümü: 1.0.0',
        'Kaynak sürümü: FNDDS 2021–2023 At A Glance (2024-10)',
        'Hazırlanış: ${_details()['preparation']}',
        'Sınırlamalar: ${_details()['limitations']}',
        _source()['source_url'] as String,
      ]) {
        expect(_resultLabel(label), findsOneWidget, reason: label);
      }
    });

    testWidgets(
      'dar ekranda gerçek sıfır, küçük pozitif ve eksik kimlikler ayırt edilir',
      (tester) async {
        tester.view.devicePixelRatio = 1;
        tester.view.physicalSize = const Size(360, 640);
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);
        final api = _Api(
          calculationReply: (request) async {
            final data = _calculated(request);
            (data['nutrients'] as Json)
              ..['fiber_g'] = 0
              ..['carbs_available_g'] = 0
              ..['protein_g'] = 0.00002;
            (data['source'] as Json)
              ..remove('fndds_food_code')
              ..['fdc_id'] = null;
            return _json(data);
          },
        );
        await _open(tester, api, _Picker());
        await _approveDraft(tester);
        await _calculate(tester);
        expect(_resultLabel('Lif: 0 g'), findsOneWidget);
        expect(
          _resultLabel('Kullanılabilir karbonhidrat: 0 g'),
          findsOneWidget,
        );
        expect(_resultLabel('Protein: 0,01 g’den az'), findsOneWidget);
        await _tap(tester, _resultLabel('Kaynak ve tarif bilgileri'));
        expect(find.textContaining('FDC kimliği:'), findsNothing);
        expect(find.textContaining('FNDDS kodu:'), findsNothing);
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'çift gönderim engellenir ve geçici hata açıkça yeniden denenebilir',
      (tester) async {
        final pending = Completer<http.Response>();
        var calls = 0;
        final api = _Api(
          calculationReply: (request) => ++calls == 1
              ? pending.future
              : Future.value(_json(_calculated(request))),
        );
        await _open(tester, api, _Picker());
        await _approveDraft(tester);
        await _calculate(tester, settle: false);
        expect(_label(_calcLoading), findsOneWidget);
        expect(_calculateButton(tester).onPressed, isNull);
        await tester.tap(_label(_calculateLabel), warnIfMissed: false);
        await tester.pump();
        expect(api.calculationRequests, hasLength(1));
        pending.complete(
          _json({
            'detail': {'code': 'invalid_portion', 'message': 'Gizli ayrıntı'},
          }, 422),
        );
        await tester.pumpAndSettle();
        expect(
          _label('Besin profili, gramaj veya onay bilgilerini kontrol edin.'),
          findsOneWidget,
        );
        expect(_label('Gizli ayrıntı'), findsNothing);
        expect(_approvalWidget(tester).value, isTrue);
        expect(_resultCard, findsNothing);
        expect(api.calculationRequests, hasLength(1));
        await _tap(tester, _label('Hesaplamayı tekrar dene'));
        expect(api.calculationRequests, hasLength(2));
        expect(_resultCard, findsOneWidget);
      },
    );

    testWidgets('timeout ve bozuk JSON sonuç üretmez', (tester) async {
      final delayed = Completer<http.Response>();
      var calls = 0;
      final api = _Api(
        calculationReply: (_) => ++calls == 1
            ? delayed.future
            : Future.value(http.Response('{', 200)),
      );
      await _open(tester, api, _Picker());
      await _approveDraft(tester);
      await _calculate(tester, settle: false);
      await tester.pump(const Duration(seconds: 21));
      await tester.pumpAndSettle();
      expect(_label('Besin sunucusu zamanında yanıt vermedi.'), findsOneWidget);
      expect(_resultCard, findsNothing);
      expect(_approvalWidget(tester).value, isTrue);
      await _tap(tester, _label('Hesaplamayı tekrar dene'));
      expect(_label('Sunucudan geçersiz besin verisi alındı.'), findsOneWidget);
      delayed.complete(_json(_calculated(api.calculationRequests.first)));
      await tester.pumpAndSettle();
      expect(_resultCard, findsNothing);
    });

    testWidgets('yemek kimliği uyuşmazlığı reddedilir', (tester) async {
      final api = _Api(
        calculationReply: (request) async =>
            _json(_calculated(request)..['food_id'] = 'asure'),
      );
      await _open(tester, api, _Picker());
      await _approveDraft(tester);
      await _calculate(tester);
      expect(_resultCard, findsNothing);
      expect(
        _label('Hesaplama yanıtı onaylanan yemekle eşleşmiyor.'),
        findsOneWidget,
      );
      expect(api.calculationRequests, hasLength(1));
    });

    for (final missingProfile in [false, true]) {
      testWidgets(
        'katalog sorunu açık yenileme gerektirir (404: $missingProfile)',
        (tester) async {
          var catalogs = 0;
          final api = _Api(
            catalogReply: () async => _json(
              _catalog()
                ..['catalog_version'] = ++catalogs == 1 ? '1.0.0' : '1.1.0',
            ),
            calculationReply: (request) async => missingProfile
                ? _json({
                    'detail': {
                      'code': 'profile_not_found',
                      'message': 'internal',
                    },
                  }, 404)
                : _json(_calculated(request)..['catalog_version'] = '1.1.0'),
          );
          await _open(tester, api, _Picker());
          await _approveDraft(tester);
          await _calculate(tester);
          expect(_resultCard, findsNothing);
          expect(_calculateButton(tester).onPressed, isNull);
          expect(_label('Hesaplamayı tekrar dene'), findsNothing);
          expect(api.catalogCalls, 1);
          await _tap(tester, _label('Besin kataloğunu yenile'));
          expect(api.catalogCalls, 2);
          expect(api.calculationRequests, hasLength(1));
          expect(_food('baklava'), findsOneWidget);
          expect(_profilePicker, findsNothing);
        },
      );
    }

    testWidgets(
      'eski başarı ve hata güncel sonucu veya yüklenmeyi değiştirmez',
      (tester) async {
        final replies = List.generate(3, (_) => Completer<http.Response>());
        var index = 0;
        final api = _Api(calculationReply: (_) => replies[index++].future);
        await _open(tester, api, _Picker());
        await _approveDraft(tester);
        await _calculate(tester, settle: false);
        await _enterPortion(tester, '151');
        await _tap(tester, _approval);
        await _calculate(tester, settle: false);
        await _enterPortion(tester, '152');
        await _tap(tester, _approval);
        await _calculate(tester, settle: false);
        replies[0].complete(_json(_calculated(api.calculationRequests[0])));
        replies[1].complete(_json({'detail': 'internal'}, 500));
        await tester.pump();
        expect(_label(_calcLoading), findsOneWidget);
        expect(_label('Besin kataloğuna şu anda erişilemiyor.'), findsNothing);
        expect(_resultCard, findsNothing);
        replies[2].complete(_json(_calculated(api.calculationRequests[2])));
        await tester.pumpAndSettle();
        expect(_resultLabel('Porsiyon: 152 g'), findsOneWidget);
      },
    );

    testWidgets(
      'profil, yemek ve istemci değişiminden sonra eski yanıtlar elenir',
      (tester) async {
        final replies = List.generate(3, (_) => Completer<http.Response>());
        var index = 0;
        final variant = _profile()
          ..['profile_id'] = 'baklava_variant'
          ..['name_tr'] = _variantName;
        final api = _Api(
          catalogReply: () async => _json(
            _catalog()
              ..['foods'] = [
                _asure(),
                _baklava()..['profiles'] = [_profile(), variant],
              ],
          ),
          calculationReply: (_) => replies[index++].future,
        );
        final picker = _Picker();
        await _open(tester, api, picker);
        await _approveDraft(tester);
        await _calculate(tester, settle: false);
        await _tap(tester, _profilePicker, settle: false);
        await tester.pump(const Duration(milliseconds: 350));
        await _tap(tester, _label(_variantName).last);
        replies[0].complete(_json(_calculated(api.calculationRequests[0])));
        await tester.pumpAndSettle();
        expect(_resultCard, findsNothing);
        await _enterPortion(tester, '80');
        await _tap(tester, _approval);
        await _calculate(tester, settle: false);
        await _tap(tester, _label('Yemeği değiştir'), settle: false);
        await _tap(tester, _food('asure'), settle: false);
        await _tap(tester, _label(_confirm));
        replies[1].complete(_json(_calculated(api.calculationRequests[1])));
        await tester.pumpAndSettle();
        expect(_resultCard, findsNothing);
        await _tap(tester, _label('Yemeği değiştir'));
        await _tap(tester, _food('baklava'));
        await _tap(tester, _label(_confirm));
        await _selectProfile(tester);
        await _enterPortion(tester, '150');
        await _tap(tester, _approval);
        await _calculate(tester, settle: false);
        await tester.pumpWidget(_app(_Api(), picker));
        replies[2].complete(_json(_calculated(api.calculationRequests[2])));
        await tester.pumpAndSettle();
        expect(_resultCard, findsNothing);
        expect(_label(_calcLoading), findsNothing);
      },
    );

    testWidgets(
      'iptaller ve sekme geçişi sonucu korur, değişiklikler temizler',
      (tester) async {
        final variant = _profile()
          ..['profile_id'] = 'baklava_variant'
          ..['name_tr'] = _variantName;
        final api = _Api(
          catalogReply: () async => _json(
            _catalog()
              ..['foods'] = [
                _asure(),
                _baklava()..['profiles'] = [_profile(), variant],
              ],
          ),
          calculationReply: (request) async => _json(_calculated(request)),
        );
        final picker = _Picker();
        await _open(tester, api, picker);
        await _choosePhoto(tester);
        await _approveDraft(tester);
        await _calculate(tester);
        await _tap(tester, _label('Yemeği değiştir'));
        await _tap(tester, _food('asure'));
        await _tap(tester, _label(_cancel));
        picker.cancelNext = true;
        await _choosePhoto(tester);
        await _tab(tester, 'Sohbet');
        await _tab(tester, 'Analiz');
        expect(_resultCard, findsOneWidget);
        expect(api.calculationRequests, hasLength(1));
        await _tap(tester, _approval);
        expect(_resultCard, findsNothing);
        await _tap(tester, _approval);
        await _calculate(tester);
        await _enterPortion(tester, '151');
        expect(_resultCard, findsNothing);
        await _tap(tester, _approval);
        await _calculate(tester);
        await _analyze(tester);
        expect(_resultCard, findsNothing);
        await _approveDraft(tester);
        await _calculate(tester);
        await _choosePhoto(tester);
        expect(_resultCard, findsNothing);
        await _approveDraft(tester);
        await _calculate(tester);
        await _selectProfile(tester, _variantName);
        expect(_resultCard, findsNothing);
      },
    );

    testWidgets('widget kapatıldıktan sonra hesaplama yanıtı göz ardı edilir', (
      tester,
    ) async {
      final pending = Completer<http.Response>();
      final api = _Api(calculationReply: (_) => pending.future);
      await _open(tester, api, _Picker());
      await _approveDraft(tester);
      await _calculate(tester, settle: false);
      await tester.pumpWidget(const SizedBox.shrink());
      pending.complete(_json(_calculated(api.calculationRequests.single)));
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
    });
  });
}


void _nutritionSafetyTests() {
  group('7.7 besin akışı güvenliği', () {
    testWidgets(
      'başarısız yenileme eski kataloğu açmaz ve yeni profil yeniden onaylanır',
      (tester) async {
        final originalCalculation = Completer<http.Response>();
        final refresh = Completer<http.Response>();
        final newProfile = _profile()
          ..['profile_id'] = 'baklava_updated'
          ..['name_tr'] = 'Yenilenen baklava profili';
        int catalogCalls = 0;
        final api = _Api(
          catalogReply: () async {
            switch (++catalogCalls) {
              case 1:
                return _json(_catalog());
              case 2:
                return refresh.future;
              default:
                return _json(
                  _catalog()
                    ..['catalog_version'] = '1.1.0'
                    ..['foods'] = [
                      _baklava()..['profiles'] = [newProfile],
                    ],
                );
            }
          },
          calculationReply: (request) async => request['portion_g'] == 150
              ? originalCalculation.future
              : _json(_calculated(request)..['catalog_version'] = '1.1.0'),
        );
        await _open(tester, api, _Picker());
        await _choosePhoto(tester);
        await _analyze(tester);
        await _approveDraft(tester, grams: '150');
        await _calculate(tester, settle: false);
        await _enterPortion(tester, '151');
        await _tap(tester, _approval);
        await _calculate(tester);
        expect(api.catalogCalls, 1);
        expect(_ready, findsNothing);
        expect(_calculateButton(tester).onPressed, isNull);
        await _tap(tester, _label('Besin kataloğunu yenile'), settle: false);
        expect(_label(_loading), findsOneWidget);
        await tester.tap(_label(_manual), warnIfMissed: false);
        await tester.pump();
        expect(api.catalogCalls, 2);

        originalCalculation.complete(
          _json(_calculated(api.calculationRequests.first)),
        );
        await tester.pump();
        expect(_resultCard, findsNothing);
        expect(_label(_loading), findsOneWidget);
        refresh.complete(
          _json({
            'detail': {
              'code': 'nutrition_catalog_unavailable',
              'message': 'internal',
            },
          }, 500),
        );
        await tester.pumpAndSettle();
        expect(_label(_loading), findsNothing);
        expect(
          _label('Besin kataloğuna şu anda erişilemiyor.'),
          findsOneWidget,
        );
        expect(_label('Model tahmini: Baklava'), findsOneWidget);
        expect(_food('baklava'), findsNothing);
        expect(_profilePicker, findsNothing);
        expect(_label(_calculateLabel), findsNothing);
        expect(api.catalogCalls, 2);

        await _tap(tester, _label('Kataloğu tekrar dene'));
        expect(api.catalogCalls, 3);
        expect(api.calculationRequests, hasLength(2));
        expect(_food('asure'), findsNothing);
        expect(_ready, findsNothing);
        await _tap(tester, _food('baklava'));
        await _tap(tester, _label(_confirm));
        await _tap(tester, _profilePicker);
        expect(_label(_baklavaProfileName), findsNothing);
        await _tap(tester, _label('Yenilenen baklava profili').last);
        expect(_portionInput(tester), isEmpty);
        expect(_approvalWidget(tester).value, isFalse);
      },
    );

    testWidgets(
      'yeni analiz geçersiz katalog için yenileme yolunu kaybettirmez',
      (tester) async {
        final api = _Api(
          calculationReply: (request) async =>
              _json(_calculated(request)..['catalog_version'] = '1.1.0'),
        );
        await _open(tester, api, _Picker());
        await _choosePhoto(tester);
        await _analyze(tester);
        await _approveDraft(tester);
        await _calculate(tester);
        await _analyze(tester);
        expect(_label('Model tahmini: Baklava'), findsOneWidget);
        expect(_profilePicker, findsNothing);
        final button = find.ancestor(
          of: _label(_manual),
          matching: find.byWidgetPredicate(
            (widget) => widget is OutlinedButton,
          ),
        );
        expect(tester.widget<OutlinedButton>(button).onPressed, isNull);
        await _tap(tester, _label('Besin kataloğunu yenile'));
        expect(api.catalogCalls, 2);
        expect(api.calculationRequests, hasLength(1));
      },
    );

    testWidgets(
      'timeout sonrası yeni gramajın başarısı eski ağ yanıtından etkilenmez',
      (tester) async {
        final timedOut = Completer<http.Response>();
        final api = _Api(
          calculationReply: (request) async => request['portion_g'] == 150
              ? timedOut.future
              : _json(_calculated(request)),
        );
        await _open(tester, api, _Picker());
        await _approveDraft(tester, grams: '150');
        await _calculate(tester, settle: false);
        await tester.pump(const Duration(seconds: 21));
        await tester.pumpAndSettle();
        expect(
          _label('Besin sunucusu zamanında yanıt vermedi.'),
          findsOneWidget,
        );
        expect(_label(_calcLoading), findsNothing);
        expect(api.calculationRequests, hasLength(1));
        expect(_approvalWidget(tester).value, isTrue);

        await _enterPortion(tester, '152');
        expect(_calculateButton(tester).onPressed, isNull);
        expect(_label('Besin sunucusu zamanında yanıt vermedi.'), findsNothing);
        await _tap(tester, _approval);
        await _calculate(tester);
        expect(_resultLabel('Porsiyon: 152 g'), findsOneWidget);
        timedOut.complete(_json(_calculated(api.calculationRequests.first)));
        await tester.pumpAndSettle();
        expect(_resultLabel('Porsiyon: 150 g'), findsNothing);
        expect(_resultLabel('Porsiyon: 152 g'), findsOneWidget);
        expect(api.calculationRequests, hasLength(2));
      },
    );

    testWidgets(
      'onayı kaldırıp aynı değerleri onaylamak eski isteği geçerli kılmaz',
      (tester) async {
        final pending = Completer<http.Response>();
        final api = _Api(calculationReply: (_) => pending.future);
        await _open(tester, api, _Picker());
        await _approveDraft(tester, grams: '150');
        await _calculate(tester, settle: false);
        await _tap(tester, _approval);
        expect(_label(_calcLoading), findsNothing);
        expect(_calculateButton(tester).onPressed, isNull);
        await _tap(tester, _approval);
        pending.complete(_json(_calculated(api.calculationRequests.single)));
        await tester.pumpAndSettle();
        expect(_resultCard, findsNothing);
        expect(_calculateButton(tester).onPressed, isNotNull);
        expect(api.calculationRequests, hasLength(1));
      },
    );

    testWidgets(
      'dar ekranda sunucu, UTF-8 ve model hataları güvenli ve tekrar denenebilir',
      (tester) async {
        tester.view.devicePixelRatio = 1;
        tester.view.physicalSize = const Size(360, 640);
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);
        const privateDetail = 'Traceback: private-server-path';
        var index = 0;
        final api = _Api(
          calculationReply: (request) async {
            final invalidModel = _calculated(request)..remove('nutrients');
            return switch (index++) {
              0 => _json({'detail': privateDetail}, 400),
              1 => _json({
                'detail': {
                  'code': 'nutrition_catalog_unavailable',
                  'message': privateDetail,
                },
              }, 500),
              2 => http.Response.bytes([0xff, 0xfe], 200),
              3 => _json(invalidModel),
              _ => _json(
                _calculated(request)..['profile_id'] = 'yanlis_profil',
              ),
            };
          },
        );
        await _open(tester, api, _Picker());
        await _approveDraft(tester);
        for (final (attempt, message) in [
          'Gönderilen besin isteği okunamadı.',
          'Besin kataloğuna şu anda erişilemiyor.',
          'Sunucudan geçersiz besin verisi alındı.',
          'Sunucudan geçersiz besin verisi alındı.',
          'Hesaplama yanıtı seçilen profil veya gramajla eşleşmiyor.',
        ].indexed) {
          if (attempt == 0) {
            await _calculate(tester);
          } else {
            await _tap(tester, _label('Hesaplamayı tekrar dene'));
          }
          expect(_label(message), findsOneWidget);
          expect(_label(privateDetail), findsNothing);
          expect(_resultCard, findsNothing);
          expect(_label(_calcLoading), findsNothing);
          expect(_approvalWidget(tester).value, isTrue);
          expect(api.calculationRequests, hasLength(attempt + 1));
        }
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'küçük enerji ve makro değerleri kendi birimleriyle gösterilir',
      (tester) async {
        final api = _Api(
          calculationReply: (request) async {
            final result = _calculated(request);
            (result['nutrients'] as Json)
              ..['energy_kcal'] = 0.001
              ..['protein_g'] = 0.001
              ..['carbs_total_g'] = 0.005
              ..['fat_g'] = 0;
            return _json(result);
          },
        );
        await _open(tester, api, _Picker());
        await _approveDraft(tester);
        await _calculate(tester);
        expect(_resultLabel('Enerji: 0,01 kcal’den az'), findsOneWidget);
        expect(_resultLabel('Protein: 0,01 g’den az'), findsOneWidget);
        expect(_resultLabel('Toplam karbonhidrat: 0,01 g'), findsOneWidget);
        expect(_resultLabel('Yağ: 0 g'), findsOneWidget);
      },
    );
  });
}

Json _threeFoods(Json extraFood) =>
    _catalog()..['foods'] = [_asure(), _baklava(), extraFood];

void _integrationRegressionTests() {
  group('7.8 birleşik Flutter regresyonu', () {
    testWidgets('hibrit yaprak sarma önerisinden 200 g besin sonucuna', (
      tester,
    ) async {
      const foodId = 'yaprak_sarma';
      const profileId = 'yaprak_sarma_rice_meatless';
      const profileName = 'Zeytinyağlı pirinçli yaprak sarma (etsiz)';
      const limitations = 'Etli yaprak sarmaya uygulanmaz.';
      final source = _source()
        ..['source_record_id'] = '58161510'
        ..['fndds_food_code'] = '58161510'
        ..['fdc_id'] = 2709064
        ..['source_url'] =
            'https://fdc.nal.usda.gov/food-details/2709064/nutrients'
        ..['original_food_description'] = 'Grape leaves stuffed with rice';
      final reference = <String, Object?>{
        ..._reference(),
        'energy_kcal': 168,
        'protein_g': 2.28,
        'carbs_total_g': 13.88,
        'fat_g': 11.95,
        'fiber_g': 3.1,
      };
      final profile = _profile()
        ..['profile_id'] = profileId
        ..['name_tr'] = profileName
        ..['name_en'] = 'Meatless grape leaf rolls with rice and olive oil'
        ..['preparation'] =
            'Asma yaprağı, pirinç, zeytinyağı, soğan ve maydanozla hazırlanan etsiz sarma.'
        ..['limitations'] = limitations
        ..['source'] = source
        ..['nutrients'] = reference;
      final food = _baklava()
        ..['food_id'] = foodId
        ..['model_class'] = foodId
        ..['name_tr'] = 'Yaprak Sarma'
        ..['name_en'] = 'Stuffed grape leaves'
        ..['profiles'] = [profile];
      final api = _Api(
        analysisReply: () async => _json(
          _predicted(
            source: 'hybrid',
            foodName: foodId,
            displayName: 'Yaprak Sarma',
            top3: [
              {
                'rank': 1,
                'class_name': foodId,
                'display_name': 'Yaprak Sarma',
                'confidence': 0.93,
              },
            ],
          ),
        ),
        catalogReply: () async => _json(_threeFoods(food)),
        calculationReply: (request) async => _json(
          _calculated(request)
            ..['food_id'] = foodId
            ..['food_name_tr'] = 'Yaprak Sarma'
            ..['food_name_en'] = food['name_en']
            ..['profile_name_tr'] = profileName
            ..['profile_name_en'] = profile['name_en']
            ..['preparation'] = profile['preparation']
            ..['limitations'] = limitations
            ..['source'] = source
            ..['reference_nutrients'] = reference
            ..['nutrients'] = {
              ...reference,
              'energy_kcal': 336,
              'protein_g': 4.56,
              'carbs_total_g': 27.76,
              'fat_g': 23.9,
              'fiber_g': 6.2,
            },
        ),
      );
      await _open(tester, api, _Picker());
      await _choosePhoto(tester);
      await _analyze(tester);
      expect(_label('Yapay zekâ tahmini'), findsOneWidget);
      expect(_label('Model puanı: %93,00'), findsOneWidget);
      expect(_label('İlk üç tahmin'), findsOneWidget);
      expect(api.catalogCalls, 0);
      await _tap(tester, _label(_suggestions));
      await _tap(tester, _food(foodId));
      expect(_label(_approved), findsNothing);
      await _tap(tester, _label(_confirm));
      await _selectProfile(tester, profileName);
      await _enterPortion(tester, '200');
      await _tap(tester, _approval);
      expect(api.calculationRequests, isEmpty);
      await _calculate(tester);
      expect(api.calculationRequests.single, {
        'profile_id': profileId,
        'portion_g': 200,
        'confirmed': true,
      });
      for (final label in [
        'Porsiyon: 200 g',
        'Enerji: 336 kcal',
        'Protein: 4,56 g',
        'Toplam karbonhidrat: 27,76 g',
        'Yağ: 23,9 g',
        'Lif: 6,2 g',
        'Kullanılabilir karbonhidrat: Veri yok',
      ]) {
        expect(_resultLabel(label), findsOneWidget);
      }
      await _tap(tester, _resultLabel('100 g referans değerleri'));
      expect(_resultLabel('Enerji: 168 kcal'), findsOneWidget);
      expect(_resultLabel('Toplam karbonhidrat: 13,88 g'), findsOneWidget);
      await _tap(tester, _resultLabel('Kaynak ve tarif bilgileri'));
      expect(_resultLabel('FNDDS kodu: 58161510'), findsOneWidget);
      expect(_resultLabel('Sınırlamalar: $limitations'), findsOneWidget);
      await _enterPortion(tester, '201');
      expect(_resultCard, findsNothing);
      expect(_calculateButton(tester).onPressed, isNull);
    });

    testWidgets(
      'fotoğrafsız beyaz pirinç akışında 50 g ve 100 g değerleri ayrıdır',
      (tester) async {
        const foodId = 'pirinc_pilavi';
        const profileId = 'pirinc_pilavi_white_rice_butter';
        const profileName = 'Tereyağı eklenmiş sade beyaz pirinç';
        const limitations =
            'Şehriyeli, et sulu veya farklı miktarda yağ içeren pilavların genel karşılığı değildir.';
        final source = _source()
          ..['source_record_id'] = '56205004'
          ..['fndds_food_code'] = '56205004'
          ..['fdc_id'] = null
          ..['source_url'] =
              'https://www.ars.usda.gov/ARSUserFiles/80400530/apps/'
              '2021-2023%20FNDDS%20At%20A%20Glance%20-%20FNDDS%20Nutrient%20Values.xlsx'
          ..['original_food_description'] =
              'Rice, white, cooked, made with butter';
        final reference = <String, Object?>{
          ..._reference(),
          'energy_kcal': 147,
          'protein_g': 2.62,
          'carbs_total_g': 27.2,
          'fat_g': 2.61,
          'fiber_g': 0.4,
        };
        final profile = _profile()
          ..['profile_id'] = profileId
          ..['name_tr'] = profileName
          ..['name_en'] = 'Plain white rice with butter'
          ..['match_scope'] = 'specific_variant'
          ..['preparation'] =
              'Pişmiş beyaz pirince tuzlu tereyağı ve tuz eklenir.'
          ..['limitations'] = limitations
          ..['source'] = source
          ..['nutrients'] = reference;
        final food = _baklava()
          ..['food_id'] = foodId
          ..['model_class'] = foodId
          ..['name_tr'] = 'Pirinç Pilavı'
          ..['name_en'] = 'Rice pilaf'
          ..['profiles'] = [profile];
        final api = _Api(
          catalogReply: () async => _json(_threeFoods(food)),
          calculationReply: (request) async => _json(
            _calculated(request)
              ..['food_id'] = foodId
              ..['food_name_tr'] = 'Pirinç Pilavı'
              ..['food_name_en'] = food['name_en']
              ..['profile_name_tr'] = profileName
              ..['profile_name_en'] = profile['name_en']
              ..['match_scope'] = 'specific_variant'
              ..['preparation'] = profile['preparation']
              ..['limitations'] = limitations
              ..['source'] = source
              ..['reference_nutrients'] = reference
              ..['nutrients'] = {
                ...reference,
                'energy_kcal': 73.5,
                'protein_g': 1.31,
                'carbs_total_g': 13.6,
                'fat_g': 1.305,
                'fiber_g': 0.2,
              },
          ),
        );
        await _open(tester, api, _Picker());
        await _manualSelect(tester, foodId);
        await _selectProfile(tester, profileName);
        await _enterPortion(tester, '50');
        await _tap(tester, _approval);
        await _calculate(tester);
        expect(api.analysisCalls, 0);
        expect(api.calculationRequests.single, {
          'profile_id': profileId,
          'portion_g': 50,
          'confirmed': true,
        });
        for (final label in [
          'Enerji: 73,5 kcal',
          'Protein: 1,31 g',
          'Toplam karbonhidrat: 13,6 g',
          'Yağ: 1,31 g',
          'Lif: 0,2 g',
          'Kullanılabilir karbonhidrat: Veri yok',
        ]) {
          expect(_resultLabel(label), findsOneWidget);
        }
        await _tap(tester, _resultLabel('100 g referans değerleri'));
        expect(_resultLabel('Enerji: 147 kcal'), findsOneWidget);
        expect(_resultLabel('Yağ: 2,61 g'), findsOneWidget);
        await _tap(tester, _resultLabel('Kaynak ve tarif bilgileri'));
        expect(
          _resultLabel('Belirli bir hazırlanış veya tarif türüne ait profil'),
          findsOneWidget,
        );
        expect(_resultLabel('Sınırlamalar: $limitations'), findsOneWidget);
      },
    );

    testWidgets(
      'bekleyen katalog fotoğraf analizini engellemez ve sekmede yinelenmez',
      (tester) async {
        final catalog = Completer<http.Response>();
        final api = _Api(catalogReply: () => catalog.future);
        await _open(tester, api, _Picker());
        await _tap(tester, _label(_manual), settle: false);
        expect(_label(_loading), findsOneWidget);
        await _tab(tester, 'Profil');
        expect(
          find.byType(UserProfileScreen),
          findsOneWidget,
        );
        final analysisTab = find.descendant(
          of: find.byType(NavigationBar),
          matching: _label('Analiz'),
        );
        await _tap(tester, analysisTab, settle: false);
        expect(_label(_loading), findsOneWidget);
        await _tap(tester, _label('Galeriden Fotoğraf Seç'), settle: false);
        await _analyze(tester);
        expect(_label('Model tahmini: Baklava'), findsOneWidget);
        expect(api.analysisCalls, 1);
        expect(api.catalogCalls, 1);
        catalog.complete(
          _json({
            'detail': {
              'code': 'nutrition_catalog_unavailable',
              'message': 'internal',
            },
          }, 500),
        );
        await tester.pumpAndSettle();
        expect(_label('Model tahmini: Baklava'), findsOneWidget);
        await _tap(tester, _label(_manual));
        expect(
          _label('Besin kataloğuna şu anda erişilemiyor.'),
          findsOneWidget,
        );
        expect(api.catalogCalls, 2);
      },
    );

    testWidgets(
      'bekleyen besin hesabı sırasında sohbet başarı ve hatası bağımsızdır',
      (tester) async {
        final pending = Completer<http.Response>();
        final api = _Api(calculationReply: (_) => pending.future);
        final chatRequests = <Json>[];
        await http.runWithClient(
          () async {
            await _open(tester, api, _Picker());
            await _approveDraft(tester, grams: '150');
            await _calculate(tester, settle: false);
            await _tab(tester, 'Sohbet');
            await tester.enterText(find.byType(TextField), 'Merhaba');
            await tester.pump();
            await _tap(tester, find.byTooltip('Mesaj gönder'));
            expect(_label('Mock sohbet yanıtı'), findsOneWidget);
            await tester.enterText(find.byType(TextField), 'İkinci soru');
            await tester.pump();
            await _tap(tester, find.byTooltip('Mesaj gönder'));
            expect(find.textContaining('Mesaj gönderilemedi.'), findsOneWidget);
            expect(_label('İkinci soru'), findsOneWidget);
            expect(chatRequests, [
              {'message': 'Merhaba', 'history': <Object>[]},
              {
                'message': 'İkinci soru',
                'history': [
                  {'role': 'user', 'content': 'Merhaba'},
                  {'role': 'assistant', 'content': 'Mock sohbet yanıtı'},
                ],
              },
            ]);
            final analysisTab = find.descendant(
              of: find.byType(NavigationBar),
              matching: _label('Analiz'),
            );
            await _tap(tester, analysisTab, settle: false);
            expect(_label(_calcLoading), findsOneWidget);
            expect(_portionInput(tester), '150');
            expect(_approvalWidget(tester).value, isTrue);
            pending.complete(
              _json(_calculated(api.calculationRequests.single)),
            );
            await tester.pumpAndSettle();
            expect(_resultLabel('Enerji: 660 kcal'), findsOneWidget);
            await _tab(tester, 'Ana Sayfa');
            await _tab(tester, 'Analiz');
            expect(_resultCard, findsOneWidget);
            expect(api.catalogCalls, 1);
            expect(api.calculationRequests, hasLength(1));
          },
          () => MockClient((request) async {
            expect(request.method, 'POST');
            expect(request.url.path, '/api/chat/send');
            chatRequests.add(
              jsonDecode(utf8.decode(request.bodyBytes)) as Json,
            );
            return chatRequests.length == 1
                ? _json({'reply': 'Mock sohbet yanıtı'})
                : _json({'detail': 'Mock failure'}, 500);
          }),
        );
      },
    );

    testWidgets(
      'yerel profil, öğün ve tüketim özeti analiz hesaplama veya sohbet isteklerine eklenmez',
      (tester) async {
        final paths = <String>[];
        void inspect(http.Request request) {
          paths.add(request.url.path);
          final body = utf8.decode(request.bodyBytes, allowMalformed: true);
          for (final privateValue in [
            'synthetic-private-id',
            'SyntheticPrivateName',
            '927.625',
            'daily_goals',
            'synthetic-private-meal-a',
            'synthetic-private-meal-b',
            '987.125',
            '987.250',
            '1974.375',
            '1974.38',
            '1974,38',
            'consumed_on_local',
            'recorded_at_utc',
          ]) {
            expect(body, isNot(contains(privateValue)));
            expect(request.url.toString(), isNot(contains(privateValue)));
            expect(request.headers.toString(), isNot(contains(privateValue)));
          }
          if (request.url.path == '/api/food/analyze') {
            final fieldNames = RegExp(r'\bname="([^"]+)"')
                .allMatches(body)
                .map((match) => match.group(1));
            expect(fieldNames, ['image']);
          }
        }

        final api = _Api(
          inspectRequest: inspect,
          calculationReply: (payload) async => _json(_calculated(payload)),
        );
        final meals = _MealRepositorySpy()
          ..saved.addAll([
            intakeMeal('synthetic-private-meal-a', energy: 987.125),
            intakeMeal('synthetic-private-meal-b', energy: 987.250),
          ]);
        await http.runWithClient(
          () async {
            await tester.pumpWidget(MaterialApp(
              theme: NutriTheme.lightTheme,
              home: NutriHomeScreen(
                httpClient: api.client,
                imagePicker: _Picker(),
                mealRepository: meals,
                now: () => DateTime(2026, 12, 21, 13),
                profileRepository: LocalUserProfileRepository.withStore(
                  const _StoredPrivacyFixture(),
                ),
              ),
            ));
            await tester.pumpAndSettle();
            expect(find.text('Merhaba, SyntheticPrivateName! 👋'), findsOneWidget);
            expect(find.text('Enerji: 1974,38 kcal'), findsOneWidget);
            await _tab(tester, 'Analiz');
            await _choosePhoto(tester);
            await _analyze(tester);
            await _approveDraft(tester, grams: '150');
            await _calculate(tester);
            expect(api.calculationRequests.single, {
              'profile_id': 'baklava_usda_mixed_nuts',
              'portion_g': 150,
              'confirmed': true,
            });
            await _tap(tester, _label('Öğünü kaydet'));
            await _tap(tester, find.descendant(
              of: find.byType(MealSaveDialog),
              matching: _label('Kaydet'),
            ));
            final snapshot = jsonEncode(meals.attempts.single.toJson());
            for (final excluded in [
              'test.png',
              '"image"',
              '"base64"',
              '"file_path"',
              '"raw_response"',
              'SyntheticPrivateName',
              'synthetic-private-id',
            ]) {
              expect(snapshot, isNot(contains(excluded)));
            }
            await _tab(tester, 'Sohbet');
            await tester.enterText(find.byType(TextField), 'Sentetik soru');
            await tester.pump();
            await _tap(tester, find.byTooltip('Mesaj gönder'));
            expect(find.text('Sentetik yanıt'), findsOneWidget);
          },
          () => MockClient((request) async {
            inspect(request);
            expect(jsonDecode(request.body), {'message': 'Sentetik soru', 'history': []});
            return _json({'reply': 'Sentetik yanıt'});
          }),
        );
        expect(paths, [
          '/api/food/analyze',
          '/api/food/catalog',
          '/api/food/nutrition/calculate',
          '/api/chat/send',
        ]);
      },
    );

    testWidgets(
      'desteklenmeyen uzantı ve 10 MB üstü fotoğraf istemcide engellenir',
      (tester) async {
        final api = _Api();
        await _open(tester, api, _Picker(name: 'test.txt'));
        await _choosePhoto(tester);
        await _analyze(tester);
        expect(
          _label('JPG, PNG veya WebP fotoğraf seçmelisin.'),
          findsOneWidget,
        );

        await tester.pumpWidget(
          _app(api, _Picker(sizeBytes: 10 * 1024 * 1024 + 1)),
        );
        await _choosePhoto(tester);
        await _analyze(tester);
        expect(_label('Fotoğraf 10 MB sınırını aşıyor.'), findsOneWidget);
        expect(api.analysisCalls, 0);
        expect(api.catalogCalls, 0);
      },
    );
  });
}
