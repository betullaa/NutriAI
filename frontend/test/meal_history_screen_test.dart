import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:image_picker/image_picker.dart';
import 'package:nutri_ai/app/theme.dart';
import 'package:nutri_ai/main.dart';
import 'package:nutri_ai/models/meal_entry.dart';
import 'package:nutri_ai/models/daily_nutrition_goals.dart';
import 'package:nutri_ai/models/user_profile.dart';
import 'package:nutri_ai/screens/meal_history_screen.dart';
import 'package:nutri_ai/services/local_meal_repository.dart';
import 'package:nutri_ai/services/local_user_profile_repository.dart';
import 'package:nutri_ai/services/meal_repository.dart';
import 'package:nutri_ai/widgets/daily_intake_card.dart';

String _dayKey(DateTime date) => date.toIso8601String().split('T').first;

DateTime _aroundToday(int offset) {
  final now = DateTime.now();
  return DateTime(now.year, now.month, now.day + offset);
}

MealEntry _meal(
  String id,
  String name, {
  String day = '2026-12-21',
  String timestamp = '2026-12-22T01:00:00Z',
}) => MealEntry.fromJson({
  'schema_version': 1,
  'entry_id': id,
  'food_id': 'baklava',
  'profile_id': 'baklava_fixture',
  'food_name_tr': name,
  'food_name_en': 'Synthetic entry',
  'profile_name_tr': 'Fıstıklı tarif örneği',
  'profile_name_en': 'Pistachio fixture',
  'portion_g': 150.125,
  'nutrients': {
    'energy_kcal': 660.125,
    'protein_g': 1.234,
    'carbs_total_g': 5.125,
    'carbs_available_g': null,
    'fat_g': 0,
    'fiber_g': 0.0001,
  },
  'catalog_version': 'fixture-catalog-v1',
  'source': {
    'source_id': 'fixture',
    'source_record_id': 'fixture-1',
    'original_food_description': 'Synthetic entry',
    'source_release': 'fixture-v1',
    'source_url': 'https://example.invalid/fixture',
    'license': 'synthetic-fixture',
    'attribution': 'Sentetik kaynak',
    'method': 'synthetic_test',
    'fdc_id': null,
  },
  'preparation': 'Pişmiş',
  'limitations': 'Sentetik tarif',
  'edible_basis': 'ready_to_eat_edible_portion',
  'source_verification': 'verified',
  'match_scope': 'specific_variant',
  'requires_user_confirmation': true,
  'estimate_note': 'Sentetik tahmin',
  'recorded_at_utc': timestamp,
  'consumed_on_local': day,
  'meal_category': 'lunch',
});

final class _MemoryStore implements MealRecordStore {
  String? data;

  @override
  Future<String?> read() async => data;

  @override
  Future<void> write(String json) async => data = json;

  @override
  Future<void> remove() async => data = null;
}

final class _Repository implements MealRepository {
  final store = _MemoryStore();
  late final _delegate = LocalMealRepository.withStore(store);
  Future<List<MealEntry>> Function()? allReply;
  Future<List<MealEntry>> Function(String)? dayReply;
  final dayRequests = <String>[];
  int allRequests = 0;
  final deletions = <(String, bool)>[];
  final clears = <bool>[];
  Completer<void>? deleteGate;
  bool failDelete = false;

  @override
  Future<List<MealEntry>> readAll() {
    allRequests++;
    return allReply?.call() ?? _delegate.readAll();
  }

  @override
  Future<List<MealEntry>> readForDay(String day) {
    dayRequests.add(day);
    return dayReply?.call(day) ?? _delegate.readForDay(day);
  }

  @override
  Future<void> save(MealEntry entry) => _delegate.save(entry);

  @override
  Future<void> delete(String entryId, {required bool confirmed}) async {
    deletions.add((entryId, confirmed));
    await deleteGate?.future;
    if (failDelete) throw StateError('TEST_PRIVATE_PAYLOAD');
    await _delegate.delete(entryId, confirmed: confirmed);
  }

  @override
  Future<void> clear({required bool confirmed}) async {
    clears.add(confirmed);
    await _delegate.clear(confirmed: confirmed);
  }
}

final class _ProfileSlot implements UserProfileRecordStore {
  String? raw;

  @override
  Future<String?> read() async => raw;

  @override
  Future<void> write(String json) async => raw = json;

  @override
  Future<void> remove() async => raw = null;
}

class _ImagePicker extends ImagePicker {
  @override
  Future<XFile?> pickImage({
    required ImageSource source,
    double? maxWidth,
    double? maxHeight,
    int? imageQuality,
    CameraDevice preferredCameraDevice = CameraDevice.rear,
    bool requestFullMetadata = true,
  }) async => XFile.fromData(
    base64Decode(
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDw'
      'AEhQGAhKmMIQAAAABJRU5ErkJggg==',
    ),
    name: 'gecmis-test.png',
    path: 'gecmis-test.png',
    mimeType: 'image/png',
  );
}

Widget _screen(MealRepository repository) => MaterialApp(
  theme: NutriTheme.lightTheme,
  locale: NutriApp.locale,
  supportedLocales: NutriApp.supportedLocales,
  localizationsDelegates: NutriApp.localizationDelegates,
  home: MealHistoryScreen(repository: repository),
);

Future<void> _tap(WidgetTester tester, String label) async {
  final finder = find.text(label);
  await tester.ensureVisible(finder);
  await tester.pump();
  await tester.tap(finder);
  await tester.pumpAndSettle();
}

Future<void> _openEntryDeletion(WidgetTester tester, String id) async {
  final button = find.byKey(ValueKey('delete-meal-$id'));
  await tester.ensureVisible(button);
  await tester.pump();
  await tester.tap(button);
  await tester.pumpAndSettle();
}

Future<void> _enterDay(WidgetTester tester, DateTime date) async {
  final picker = find.byType(DatePickerDialog);
  final strings = MaterialLocalizations.of(tester.element(picker));
  final switchMode = find.byTooltip(strings.inputDateModeButtonLabel);
  if (switchMode.evaluate().isNotEmpty) {
    await tester.tap(switchMode);
    await tester.pumpAndSettle();
  }
  await tester.enterText(
    find.descendant(of: picker, matching: find.byType(TextField)),
    strings.formatCompactDate(date),
  );
  await _tap(tester, 'Seç');
}

void main() {
  testWidgets('karma geçmiş manuel kaydı birimiyle gösterir ve siler', (
    tester,
  ) async {
    final store = _MemoryStore();
    final repository = LocalMealRepository.withStore(store);
    await repository.save(_meal('catalog_mix', 'Baklava', day: '2026-12-20'));
    await repository.saveRecord(
      ManualMealEntry(
        entryId: 'manual_mix',
        productName: 'Örnek içecek',
        amount: 150,
        amountUnit: ManualAmountUnit.milliliter,
        nutrients: ManualNutrients(energyKcal: 0, proteinG: null),
        recordedAtUtc: DateTime.utc(2026, 12, 22),
        consumedOnLocal: '2026-12-21',
        confirmed: true,
      ),
    );
    await tester.pumpWidget(
      MaterialApp(
        theme: NutriTheme.lightTheme,
        home: MealHistoryScreen(repository: repository),
      ),
    );
    await tester.pumpAndSettle();
    expect(find.text('Örnek içecek'), findsOneWidget);
    expect(find.text('Kullanıcı tarafından girildi'), findsOneWidget);
    expect(find.text('Porsiyon: 150 ml'), findsOneWidget);
    expect(find.textContaining('Veri yok'), findsWidgets);
    await tester.pumpWidget(
      MaterialApp(
        theme: NutriTheme.lightTheme,
        home: Scaffold(
          body: DailyIntakeCard(
            repository: repository,
            now: () => DateTime(2026, 12, 21, 12),
            revision: 0,
            onOpenHistory: () {},
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    expect(
      find.text('Kısmi toplam, yalnızca değeri bilinen öğünleri içerir.'),
      findsNothing,
    );
    await repository.save(
      _meal('catalog_today', 'Bugünkü yemek', day: '2026-12-21'),
    );
    await tester.pumpWidget(
      MaterialApp(
        theme: NutriTheme.lightTheme,
        home: Scaffold(
          body: DailyIntakeCard(
            repository: repository,
            now: () => DateTime(2026, 12, 21, 12),
            revision: 1,
            onOpenHistory: () {},
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    expect(
      find.text('Kısmi toplam, yalnızca değeri bilinen öğünleri içerir.'),
      findsOneWidget,
    );
    await tester.pumpWidget(
      MaterialApp(
        theme: NutriTheme.lightTheme,
        home: MealHistoryScreen(repository: repository),
      ),
    );
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const ValueKey('delete-meal-manual_mix')));
    await tester.pumpAndSettle();
    expect(find.text('Örnek içecek'), findsWidgets);
    await tester.tap(find.text('Sil').last);
    await tester.pumpAndSettle();
    expect(find.text('Örnek içecek'), findsNothing);
    expect(
      (await repository.readRecords()).map((entry) => entry.entryId),
      containsAll(['catalog_mix', 'catalog_today']),
    );
  });

  testWidgets(
    'Ana Sayfa geçmişi profil ve HTTP olmadan açar, analiz durumunu korur',
    (tester) async {
      final repository = _Repository();
      final requests = <Uri>[];
      final httpClient = MockClient((request) async {
        requests.add(request.url);
        return http.Response('', 500);
      });
      addTearDown(httpClient.close);
      await tester.pumpWidget(
        MaterialApp(
          theme: NutriTheme.lightTheme,
          home: NutriHomeScreen(
            httpClient: httpClient,
            imagePicker: _ImagePicker(),
            mealRepository: repository,
          ),
        ),
      );
      await _tap(tester, 'Analiz');
      await _tap(tester, 'Galeriden Fotoğraf Seç');
      expect(find.text('gecmis-test.png'), findsOneWidget);
      await _tap(tester, 'Ana Sayfa');
      expect(find.text('MERHABA! 👋'), findsOneWidget);
      await _tap(tester, 'Beslenme geçmişi');
      expect(find.byType(MealHistoryScreen), findsOneWidget);
      expect(find.text('Henüz hiçbir öğün kaydedilmedi.'), findsOneWidget);
      await tester.pageBack();
      await tester.pumpAndSettle();
      await repository.save(_meal('test-1', 'Yeni kaydedilmiş öğün'));
      await _tap(tester, 'Beslenme geçmişi');
      expect(find.text('Yeni kaydedilmiş öğün'), findsOneWidget);
      expect(repository.allRequests, 2);
      await tester.pageBack();
      await tester.pumpAndSettle();
      await _tap(tester, 'Analiz');
      expect(find.text('gecmis-test.png'), findsOneWidget);
      expect(requests, isEmpty);
    },
  );

  testWidgets('yüklenme, genel boş geçmiş ve boş gün ayrı gösterilir', (
    tester,
  ) async {
    final pending = Completer<List<MealEntry>>();
    final repository = _Repository()..allReply = () => pending.future;
    await tester.pumpWidget(_screen(repository));
    expect(find.text('Beslenme geçmişi yükleniyor…'), findsOneWidget);
    expect(find.text('Henüz hiçbir öğün kaydedilmedi.'), findsNothing);
    pending.complete([]);
    await tester.pumpAndSettle();
    expect(find.text('Henüz hiçbir öğün kaydedilmedi.'), findsOneWidget);
    await _tap(tester, 'Bugün');
    expect(find.text('Seçilen tarihte öğün bulunamadı.'), findsOneWidget);
    expect(repository.dayRequests, [_dayKey(_aroundToday(0))]);
  });

  testWidgets('tüketim günü ve kayıt zamanı grupları doğru sıralar', (
    tester,
  ) async {
    tester.view.devicePixelRatio = 1;
    tester.view.physicalSize = const Size(850, 1200);
    addTearDown(tester.view.resetDevicePixelRatio);
    addTearDown(tester.view.resetPhysicalSize);
    final repository = _Repository();
    await repository.save(
      _meal('test-a', 'Eski gün', timestamp: '2026-12-23T01:00:00Z'),
    );
    await repository.save(
      _meal('test-b', 'Önce kaydedilen', day: '2026-12-22'),
    );
    await repository.save(
      _meal(
        'test-c',
        'Son kaydedilen',
        day: '2026-12-22',
        timestamp: '2026-12-22T17:00:00Z',
      ),
    );
    await tester.pumpWidget(_screen(repository));
    await tester.pumpAndSettle();
    double top(String label) => tester.getTopLeft(find.text(label)).dy;
    expect(top('22 Aralık 2026'), lessThan(top('Son kaydedilen')));
    expect(top('Son kaydedilen'), lessThan(top('Önce kaydedilen')));
    expect(top('Önce kaydedilen'), lessThan(top('21 Aralık 2026')));
    expect(top('21 Aralık 2026'), lessThan(top('Eski gün')));
  });

  testWidgets('Bugün, tarih seçimi, gelecek tarih reddi ve iptal', (
    tester,
  ) async {
    final yesterday = _aroundToday(-1);
    final today = _aroundToday(0);
    final repository = _Repository();
    await repository.save(_meal('today', 'Bugünkü kayıt', day: _dayKey(today)));
    await repository.save(
      _meal('prior', 'Dünkü kayıt', day: _dayKey(yesterday)),
    );
    await tester.pumpWidget(_screen(repository));
    await tester.pumpAndSettle();
    await _tap(tester, 'Bugün');
    expect(find.text('Bugünkü kayıt'), findsOneWidget);
    expect(find.text('Dünkü kayıt'), findsNothing);
    await _tap(tester, 'Tarih seç');
    final picker = find.byType(DatePickerDialog);
    final strings = MaterialLocalizations.of(tester.element(picker));
    expect(strings.firstDayOfWeekIndex, 1);
    expect(strings.narrowWeekdays, contains('Ç'));
    expect(
      find.descendant(
        of: picker,
        matching: find.text(strings.formatMonthYear(today)),
      ),
      findsOneWidget,
    );
    expect(
      tester.widget<DatePickerDialog>(find.byType(DatePickerDialog)).lastDate,
      today,
    );
    await _enterDay(tester, _aroundToday(1));
    expect(find.text('Bugün veya geçmiş bir gün seç.'), findsOneWidget);
    await _enterDay(tester, yesterday);
    expect(find.textContaining('Seçilen gün:'), findsOneWidget);
    expect(find.text('Dünkü kayıt'), findsOneWidget);
    expect(find.text('Bugünkü kayıt'), findsNothing);
    await _tap(tester, 'Tarih seç');
    await _tap(tester, 'İptal');
    expect(find.text('Dünkü kayıt'), findsOneWidget);
    expect(repository.dayRequests, [_dayKey(today), _dayKey(yesterday)]);
    await _tap(tester, 'Tüm öğünler');
    expect(find.text('Dünkü kayıt'), findsOneWidget);
    expect(find.text('Bugünkü kayıt'), findsOneWidget);
  });

  testWidgets('dar ekranda uzun Türkçe metni ve kayıtlı ayrıntıları gösterir', (
    tester,
  ) async {
    tester.view.devicePixelRatio = 1;
    tester.view.physicalSize = const Size(320, 720);
    tester.platformDispatcher.textScaleFactorTestValue = 2;
    addTearDown(tester.view.resetDevicePixelRatio);
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
    final repository = _Repository();
    final name = 'Fıstıklı Çıtır Börek ve Öğle Yemeği ' * 4;
    await repository.save(_meal('test-1', name));
    await tester.pumpWidget(_screen(repository));
    await tester.pumpAndSettle();
    for (final label in [
      name,
      'Besin profili: Fıstıklı tarif örneği',
      'Porsiyon: 150,13 g',
      'Enerji: 660,13 kcal',
      'Protein: 1,23 g',
      'Toplam karbonhidrat: 5,13 g',
      'Yağ: 0 g',
      'Lif: 0,01 g’den az',
      'Öğün: Öğle yemeği',
    ]) {
      expect(find.text(label), findsOneWidget);
    }
    await _tap(tester, 'Kaynak ve öğün ayrıntıları');
    for (final label in [
      'Kullanılabilir karbonhidrat: Veri yok',
      'Kaynak: Sentetik kaynak (fixture)',
      'Kaynak kayıt kimliği: fixture-1',
      'Kaynak sürümü: fixture-v1',
      'Katalog sürümü: fixture-catalog-v1',
      'Hazırlanış: Pişmiş',
      'Belirli bir hazırlanış veya tarif türüne ait profil',
      'Tahmin notu: Sentetik tahmin',
      'Sınırlamalar: Sentetik tarif',
    ]) {
      expect(find.text(label), findsOneWidget);
    }
    expect(tester.takeException(), isNull);
  });

  testWidgets('masaüstünde geçmiş başlığı ve liste 768 pikselde hizalanır', (
    tester,
  ) async {
    tester.view.devicePixelRatio = 1;
    tester.view.physicalSize = const Size(1120, 850);
    addTearDown(tester.view.resetDevicePixelRatio);
    addTearDown(tester.view.resetPhysicalSize);
    final repository = _Repository();
    for (var index = 0; index < 24; index++) {
      await repository.save(_meal('meal-$index', 'Kayıt $index'));
    }
    await tester.pumpWidget(_screen(repository));
    await tester.pumpAndSettle();
    final list = find.byType(CustomScrollView);
    expect(tester.getSize(list).width, 768);
    expect(tester.getCenter(list).dx, 560);
    expect(find.text('21 Aralık 2026'), findsOneWidget);
    expect(find.byTooltip('Öğünü sil: Kayıt 0'), findsOneWidget);
    expect(find.text('Kayıt 9'), findsNothing);
    await tester.scrollUntilVisible(
      find.text('Kayıt 9'),
      480,
      scrollable: find.byType(Scrollable),
    );
    expect(find.text('Kayıt 9'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets(
    'depo hataları boş sayılmaz, yeniden deneme ve yenileme günceller',
    (tester) async {
      final repository = _Repository();
      await repository.save(
        _meal('test-1', 'Kayıtlı öğün', day: _dayKey(_aroundToday(-1))),
      );
      await tester.pumpWidget(_screen(repository));
      await tester.pumpAndSettle();
      expect(find.text('Kayıtlı öğün'), findsOneWidget);
      final cases = {
        MealStorageError.unavailable: 'Beslenme geçmişi okunamadı.',
        MealStorageError.corruptCollection: 'Beslenme geçmişi kaydı bozuk.',
        MealStorageError.unsupportedSchema:
            'Beslenme geçmişi kaydının sürümü desteklenmiyor.',
      };
      for (final error in cases.entries) {
        repository.allReply = () async => throw MealStorageException(error.key);
        await tester.tap(find.byTooltip('Geçmişi yenile'));
        await tester.pumpAndSettle();
        expect(find.text(error.value), findsOneWidget);
        expect(find.text('Kayıtlı öğün'), findsNothing);
        expect(find.text('Henüz hiçbir öğün kaydedilmedi.'), findsNothing);
        repository.allReply = null;
        await _tap(tester, 'Tekrar dene');
        expect(find.text('Kayıtlı öğün'), findsOneWidget);
      }
      await _tap(tester, 'Bugün');
      expect(find.text('Seçilen tarihte öğün bulunamadı.'), findsOneWidget);
      repository.dayReply = (_) async =>
          throw const MealStorageException(MealStorageError.unavailable);
      await tester.tap(find.byTooltip('Geçmişi yenile'));
      await tester.pumpAndSettle();
      expect(find.text('Beslenme geçmişi okunamadı.'), findsOneWidget);
      expect(find.text('Seçilen tarihte öğün bulunamadı.'), findsNothing);
    },
  );

  testWidgets(
    'gecikmiş yanıt yeni filtreyi veya kapatılan ekranı değiştirmez',
    (tester) async {
      final staleAll = Completer<List<MealEntry>>();
      final staleDay = Completer<List<MealEntry>>();
      final repository = _Repository()..allReply = () => staleAll.future;
      await repository.save(
        _meal('today', 'Yeni filtre sonucu', day: _dayKey(_aroundToday(0))),
      );
      await tester.pumpWidget(_screen(repository));
      await _tap(tester, 'Bugün');
      expect(find.text('Yeni filtre sonucu'), findsOneWidget);
      staleAll.complete([_meal('stale', 'Eski filtre sonucu')]);
      await tester.pumpAndSettle();
      expect(find.text('Yeni filtre sonucu'), findsOneWidget);
      expect(find.text('Eski filtre sonucu'), findsNothing);
      repository.dayReply = (_) => staleDay.future;
      await tester.tap(find.byTooltip('Geçmişi yenile'));
      await tester.pump();
      await tester.pumpWidget(const SizedBox.shrink());
      staleDay.completeError(
        const MealStorageException(MealStorageError.unavailable),
      );
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'tek öğün açık onayla doğru kimlikten ve yalnızca bir kez silinir',
    (tester) async {
      final repository = _Repository();
      await repository.save(
        _meal('target', 'Silinecek Baklava', day: '2026-12-22'),
      );
      await repository.save(_meal('keep', 'Korunan kayıt'));
      await tester.pumpWidget(_screen(repository));
      await tester.pumpAndSettle();
      await _openEntryDeletion(tester, 'target');
      final dialog = find.byType(AlertDialog);
      for (final text in [
        'Silinecek Baklava',
        'Porsiyon: 150,13 g',
        'Tüketim tarihi: 22 Aralık 2026',
        'Bu işlem geri alınamaz.',
      ]) {
        expect(
          find.descendant(of: dialog, matching: find.text(text)),
          findsOneWidget,
        );
      }
      await _tap(tester, 'Vazgeç');
      expect(repository.deletions, isEmpty);
      final gate = repository.deleteGate = Completer<void>();
      await _openEntryDeletion(tester, 'target');
      await tester.tap(find.text('Sil'));
      await tester.tap(find.text('Sil'), warnIfMissed: false);
      await tester.pumpAndSettle();
      expect(repository.deletions, [('target', true)]);
      expect(find.text('Silinecek Baklava'), findsOneWidget);
      expect(find.text('Geçmiş güncelleniyor…'), findsOneWidget);
      gate.complete();
      await tester.pumpAndSettle();
      expect(find.text('Silinecek Baklava'), findsNothing);
      expect((await repository.readAll()).single.entryId, 'keep');
    },
  );

  testWidgets('silme hatası kaydı korur ve yeniden deneme onay gerektirir', (
    tester,
  ) async {
    final repository = _Repository()..failDelete = true;
    await repository.save(_meal('target', 'Korunacak öğün'));
    await tester.pumpWidget(_screen(repository));
    await tester.pumpAndSettle();
    await _openEntryDeletion(tester, 'target');
    await _tap(tester, 'Sil');
    expect(find.text('Öğün silinemedi.'), findsOneWidget);
    expect(find.text('Korunacak öğün'), findsOneWidget);
    expect(find.textContaining('TEST_PRIVATE_PAYLOAD'), findsNothing);
    repository.failDelete = false;
    await _tap(tester, 'Silmeyi tekrar dene');
    expect(repository.deletions, [('target', true)]);
    await _tap(tester, 'Sil');
    expect(repository.deletions, [('target', true), ('target', true)]);
    expect(find.text('Henüz hiçbir öğün kaydedilmedi.'), findsOneWidget);
    expect(find.text('Tüm geçmişi sil'), findsNothing);
  });

  testWidgets(
    'aktif boş gün filtresinde bile tüm geçmiş için ayrı onay alınır',
    (tester) async {
      final repository = _Repository();
      await repository.save(
        _meal('old-1', 'İlk kayıt', day: _dayKey(_aroundToday(-1))),
      );
      await repository.save(
        _meal('old-2', 'İkinci kayıt', day: _dayKey(_aroundToday(-2))),
      );
      await tester.pumpWidget(_screen(repository));
      await tester.pumpAndSettle();
      await _tap(tester, 'Bugün');
      expect(find.text('Seçilen tarihte öğün bulunamadı.'), findsOneWidget);
      await _tap(tester, 'Tüm geçmişi sil');
      expect(find.text('Tüm geçmiş silinsin mi?'), findsOneWidget);
      expect(
        find.textContaining('tarih filtresinden bağımsız'),
        findsOneWidget,
      );
      expect(find.textContaining('bütün günlerdeki'), findsOneWidget);
      await _tap(tester, 'Vazgeç');
      expect(repository.clears, isEmpty);
      await _tap(tester, 'Tüm geçmişi sil');
      await _tap(tester, 'Sil');
      expect(repository.clears, [true]);
      expect(await repository.readAll(), isEmpty);
      expect(find.text('Henüz hiçbir öğün kaydedilmedi.'), findsOneWidget);
      expect(find.text('Tüm geçmişi sil'), findsNothing);
      expect(find.textContaining('Şifreleme garantisi yoktur'), findsOneWidget);
    },
  );

  testWidgets(
    'bozuk veya desteklenmeyen geçmiş yalnızca açık onayla sıfırlanır',
    (tester) async {
      for (final raw in ['{bozuk', '{"schema_version":2,"entries":[]}']) {
        final repository = _Repository()..store.data = raw;
        await tester.pumpWidget(_screen(repository));
        await tester.pumpAndSettle();
        expect(repository.store.data, raw);
        expect(find.text('Tüm geçmişi sil'), findsNothing);
        await _tap(tester, 'Okunamayan geçmişi sıfırla');
        await _tap(tester, 'Vazgeç');
        expect(repository.store.data, raw);
        expect(repository.clears, isEmpty);
        await _tap(tester, 'Okunamayan geçmişi sıfırla');
        await _tap(tester, 'Sıfırla');
        expect(repository.clears, [true]);
        expect(repository.store.data, isNull);
        expect(find.text('Henüz hiçbir öğün kaydedilmedi.'), findsOneWidget);
      }
    },
  );

  testWidgets('eski okuma yanıtı silinmiş öğünü yeniden göstermez', (
    tester,
  ) async {
    final stale = Completer<List<MealEntry>>();
    final target = _meal(
      'late',
      'Gecikmiş kayıt',
      day: _dayKey(_aroundToday(0)),
    );
    final repository = _Repository()..allReply = () => stale.future;
    await repository.save(target);
    await tester.pumpWidget(_screen(repository));
    await _tap(tester, 'Bugün');
    repository.allReply = null;
    await _openEntryDeletion(tester, 'late');
    await _tap(tester, 'Sil');
    stale.complete([target]);
    await tester.pumpAndSettle();
    expect(find.text('Gecikmiş kayıt'), findsNothing);
    expect(find.text('Seçilen tarihte öğün bulunamadı.'), findsOneWidget);
  });

  testWidgets(
    'silme kapsamı günlük özet ile profil ve hedef bağımsızlığını korur',
    (tester) async {
      final now = _aroundToday(0);
      final meals = _Repository();
      await meals.save(_meal('today', 'Bugünkü kayıt', day: _dayKey(now)));
      await meals.save(
        _meal('prior', 'Önceki kayıt', day: _dayKey(_aroundToday(-1))),
      );
      final profileSlot = _ProfileSlot();
      final profiles = LocalUserProfileRepository.withStore(profileSlot);
      final profile = UserProfile(
        profileId: 'synthetic-profile',
        displayName: 'Sentetik',
        dailyGoals: DailyNutritionGoals({DailyNutrient.energy: 1800}),
      );
      await profiles.save(profile);
      final originalProfile = profileSlot.raw;
      final client = MockClient(
        (request) async => fail('Beklenmeyen HTTP isteği.'),
      );
      addTearDown(client.close);
      await tester.pumpWidget(
        MaterialApp(
          home: NutriHomeScreen(
            mealRepository: meals,
            httpClient: client,
            profileRepository: profiles,
            now: () => now,
          ),
        ),
      );
      await tester.pumpAndSettle();
      Future<void> returnHome() async {
        await tester.pageBack();
        await tester.pumpAndSettle();
      }

      await _tap(tester, 'Beslenme geçmişi');
      await _openEntryDeletion(tester, 'prior');
      await _tap(tester, 'Sil');
      await returnHome();
      expect(find.text('Enerji: 660,13 kcal'), findsOneWidget);

      meals.failDelete = true;
      await _tap(tester, 'Beslenme geçmişi');
      await _openEntryDeletion(tester, 'today');
      await _tap(tester, 'Sil');
      await returnHome();
      expect(find.text('Enerji: 660,13 kcal'), findsOneWidget);
      meals.failDelete = false;
      await _tap(tester, 'Beslenme geçmişi');
      await _openEntryDeletion(tester, 'today');
      await _tap(tester, 'Sil');
      await returnHome();
      expect(find.text('Öğün kaydedilmedi'), findsOneWidget);
      expect(find.text('Enerji: 660,13 kcal'), findsNothing);

      await meals.save(_meal('new', 'Yeni kayıt', day: _dayKey(now)));
      await _tap(tester, 'Beslenme geçmişi');
      await _tap(tester, 'Tüm geçmişi sil');
      await _tap(tester, 'Sil');
      await returnHome();
      expect(profileSlot.raw, originalProfile);
      expect(find.text('Merhaba, Sentetik! 👋'), findsOneWidget);
      expect(find.text('Enerji (kcal): 1800'), findsOneWidget);
      expect(find.text('Öğün kaydedilmedi'), findsOneWidget);

      await meals.save(
        _meal('keep', 'Profil silinince korunan öğün', day: _dayKey(now)),
      );
      final profileTab = find.descendant(
        of: find.byType(NavigationBar),
        matching: find.text('Profil'),
      );
      await tester.tap(profileTab);
      await tester.pumpAndSettle();
      final profileDelete = find.text('Profili sil');
      await tester.ensureVisible(profileDelete);
      await tester.pump();
      await tester.tap(profileDelete);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 300));
      expect(find.textContaining('Öğün geçmişi korunur.'), findsOneWidget);
      await _tap(tester, 'Kaydı sil');
      expect(await profiles.read(), isNull);
      expect((await meals.readAll()).single.entryId, 'keep');
      await _tap(tester, 'Ana Sayfa');
      expect(find.text('Enerji: 660,13 kcal'), findsOneWidget);
    },
  );
}
