import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:nutri_ai/app/theme.dart';
import 'package:nutri_ai/main.dart';
import 'package:nutri_ai/models/daily_intake_summary.dart';
import 'package:nutri_ai/models/meal_entry.dart';
import 'package:nutri_ai/screens/manual_nutrition_screen.dart';
import 'package:nutri_ai/screens/meal_history_screen.dart';
import 'package:nutri_ai/services/local_meal_repository.dart';
import 'package:nutri_ai/widgets/daily_intake_card.dart';

final class _Store implements MealRecordStore {
  String? value;
  @override
  Future<Object?> read() async => value;
  @override
  Future<void> write(String json) async => value = json;
  @override
  Future<void> remove() async => value = null;
}

Finder _field(String label) => find.widgetWithText(TextFormField, label);

Future<void> _enter(WidgetTester tester, String label, String text) async {
  await tester.ensureVisible(_field(label));
  await tester.enterText(_field(label), text);
  await tester.pump();
}

void main() {
  testWidgets('geçmiş tarih seçimi kayda, geçmişe ve o günün özetine yansır', (
    tester,
  ) async {
    final repository = LocalMealRepository.withStore(_Store());
    await tester.pumpWidget(
      MaterialApp(
        theme: NutriTheme.lightTheme,
        locale: NutriApp.locale,
        supportedLocales: NutriApp.supportedLocales,
        localizationsDelegates: NutriApp.localizationDelegates,
        home: Builder(
          builder: (context) => Scaffold(
            body: TextButton(
              onPressed: () => Navigator.push(
                context,
                MaterialPageRoute<void>(
                  builder: (_) => ManualNutritionScreen(
                    repository: repository,
                    now: () => DateTime(2026, 12, 21, 12),
                    onSaved: () {},
                  ),
                ),
              ),
              child: const Text('Aç'),
            ),
          ),
        ),
      ),
    );
    await tester.tap(find.text('Aç'));
    await tester.pumpAndSettle();
    await _enter(tester, 'Yemek veya ürün adı', 'Tarihli örnek');
    await _enter(tester, 'Enerji (kcal)', '200');
    await _enter(tester, 'Tüketilen miktar (g)', '100');
    tester.testTextInput.hide();
    await tester.pumpAndSettle();
    await tester.ensureVisible(find.textContaining('Tüketim tarihi:'));
    expect(find.textContaining('21 Aralık 2026'), findsOneWidget);
    await tester.tap(find.textContaining('Tüketim tarihi:'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('İptal'));
    await tester.pumpAndSettle();
    expect(find.textContaining('21 Aralık 2026'), findsOneWidget);
    await tester.tap(find.textContaining('Tüketim tarihi:'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('20').last);
    await tester.tap(find.text('Seç'));
    await tester.pumpAndSettle();
    expect(find.textContaining('20 Aralık 2026'), findsOneWidget);
    await tester.ensureVisible(find.text('Tüketimi hesapla'));
    await tester.tap(find.text('Tüketimi hesapla'));
    await tester.pumpAndSettle();
    await tester.ensureVisible(find.text('Öğünü kaydet'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Öğünü kaydet'));
    await tester.pumpAndSettle();
    expect(find.textContaining('20 Aralık 2026'), findsWidgets);
    await tester.tap(find.text('Onayla ve kaydet'));
    await tester.pumpAndSettle();
    final selected = await repository.readRecordsForDay('2026-12-20');
    final today = await repository.readRecordsForDay('2026-12-21');
    expect(selected, hasLength(1));
    expect(today, isEmpty);
    expect(
      DailyIntakeSummary.fromMeals('2026-12-20', selected).energy.total,
      200,
    );
    expect(DailyIntakeSummary.fromMeals('2026-12-21', today).mealCount, 0);
    await tester.pumpWidget(
      MaterialApp(
        theme: NutriTheme.lightTheme,
        home: MealHistoryScreen(repository: repository),
      ),
    );
    await tester.pumpAndSettle();
    expect(find.text('Tarihli örnek'), findsOneWidget);
    expect(find.textContaining('20 Aralık 2026'), findsOneWidget);
    await tester.pumpWidget(
      MaterialApp(
        theme: NutriTheme.lightTheme,
        home: Scaffold(
          body: DailyIntakeCard(
            repository: repository,
            now: () => DateTime(2026, 12, 20, 12),
            revision: 0,
            onOpenHistory: () {},
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    expect(find.text('Enerji: 200 kcal'), findsOneWidget);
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
    expect(find.text('Öğün kaydedilmedi'), findsOneWidget);
    expect(find.text('Enerji: 200 kcal'), findsNothing);
  });

  testWidgets('analizden fotoğrafsız manuel forma erişilir', (tester) async {
    final repository = LocalMealRepository.withStore(_Store());
    await tester.pumpWidget(
      MaterialApp(
        theme: NutriTheme.lightTheme,
        home: NutriHomeScreen(mealRepository: repository),
      ),
    );
    await tester.tap(
      find.descendant(
        of: find.byType(NavigationBar),
        matching: find.text('Analiz'),
      ),
    );
    await tester.pumpAndSettle();
    await tester.ensureVisible(find.text('Besin değerlerini manuel gir'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Besin değerlerini manuel gir'));
    await tester.pumpAndSettle();
    expect(find.text('Yemek veya ürün adı'), findsOneWidget);
    expect(await repository.readRecords(), isEmpty);
  });

  testWidgets('form doğrulama, önizleme, iptal, onay ve geçmiş', (
    tester,
  ) async {
    final repository = LocalMealRepository.withStore(_Store());
    var saved = 0;
    await tester.pumpWidget(
      MaterialApp(
        theme: NutriTheme.lightTheme,
        home: Builder(
          builder: (context) => Scaffold(
            body: TextButton(
              onPressed: () => Navigator.push(
                context,
                MaterialPageRoute<void>(
                  builder: (_) => ManualNutritionScreen(
                    repository: repository,
                    now: () => DateTime(2026, 12, 21, 12),
                    onSaved: () => saved++,
                  ),
                ),
              ),
              child: const Text('Aç'),
            ),
          ),
        ),
      ),
    );
    await tester.tap(find.text('Aç'));
    await tester.pumpAndSettle();
    await _enter(tester, 'Yemek veya ürün adı', 'Örnek ürün');
    await _enter(tester, 'Enerji (kcal)', '-2');
    await _enter(tester, 'Tüketilen miktar (g)', '150');
    await tester.ensureVisible(find.text('Tüketimi hesapla'));
    await tester.tap(find.text('Tüketimi hesapla'));
    await tester.pumpAndSettle();
    expect(
      find.text('Geçerli, negatif olmayan bir değer girin.'),
      findsOneWidget,
    );
    expect(await repository.readRecords(), isEmpty);
    await _enter(tester, 'Enerji (kcal)', '200');
    await _enter(tester, 'Yağ (g)', '0');
    await tester.ensureVisible(find.text('Tüketimi hesapla'));
    await tester.tap(find.text('Tüketimi hesapla'));
    await tester.pumpAndSettle();
    expect(find.text('Enerji: 300 kcal'), findsOneWidget);
    expect(find.text('Protein: Veri yok'), findsOneWidget);
    expect(find.text('Yağ: 0 g'), findsOneWidget);
    tester.testTextInput.hide();
    await tester.pumpAndSettle();
    await tester.ensureVisible(find.text('Öğünü kaydet'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Öğünü kaydet'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Vazgeç'));
    await tester.pumpAndSettle();
    expect(await repository.readRecords(), isEmpty);
    await tester.ensureVisible(find.text('Öğünü kaydet'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Öğünü kaydet'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Onayla ve kaydet'));
    await tester.pumpAndSettle();
    expect(saved, 1);
    final records = await repository.readRecords();
    expect(records, hasLength(1));
    final meal = records.single as ManualMealEntry;
    expect(meal.nutrients.energyKcal, 300);
    expect(meal.nutrients.proteinG, isNull);
    final summary = DailyIntakeSummary.fromMeals('2026-12-21', records);
    expect(summary.energy.total, 300);
    expect(summary.protein.total, isNull);
    await tester.pumpWidget(
      MaterialApp(
        theme: NutriTheme.lightTheme,
        home: MealHistoryScreen(repository: repository),
      ),
    );
    await tester.pumpAndSettle();
    expect(find.text('Örnek ürün'), findsOneWidget);
    expect(find.text('Kullanıcı tarafından girildi'), findsOneWidget);
  });

  testWidgets('mililitre ve porsiyon aynı birimle hesaplanır', (tester) async {
    final repository = LocalMealRepository.withStore(_Store());
    await tester.pumpWidget(
      MaterialApp(
        theme: NutriTheme.lightTheme,
        home: ManualNutritionScreen(
          repository: repository,
          now: DateTime.now,
          onSaved: () {},
        ),
      ),
    );
    await tester.tap(find.text('Gram'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Mililitre').last);
    await tester.pumpAndSettle();
    await _enter(tester, 'Yemek veya ürün adı', 'İçecek');
    await _enter(tester, 'Enerji (kcal)', '40');
    await _enter(tester, 'Tüketilen miktar (ml)', '250');
    await tester.ensureVisible(find.text('Tüketimi hesapla'));
    await tester.tap(find.text('Tüketimi hesapla'));
    await tester.pumpAndSettle();
    expect(find.text('Enerji: 100 kcal'), findsOneWidget);
    expect(find.text('Tüketilen miktar (g)'), findsNothing);
  });

  for (final width in [320.0, 390.0, 430.0, 1120.0]) {
    testWidgets('manuel form dar ve geniş ekranda erişilebilir $width', (
      tester,
    ) async {
      tester.view.devicePixelRatio = 1;
      tester.view.physicalSize = Size(width, 900);
      addTearDown(tester.view.resetDevicePixelRatio);
      addTearDown(tester.view.resetPhysicalSize);
      final repository = LocalMealRepository.withStore(_Store());
      await tester.pumpWidget(
        MaterialApp(
          theme: NutriTheme.lightTheme,
          builder: (context, child) => MediaQuery(
            data: MediaQuery.of(
              context,
            ).copyWith(textScaler: const TextScaler.linear(2)),
            child: child!,
          ),
          home: ManualNutritionScreen(
            repository: repository,
            now: DateTime.now,
            onSaved: () {},
          ),
        ),
      );
      await tester.pumpAndSettle();
      await _enter(tester, 'Yemek veya ürün adı', 'Uzun Türkçe yemek adı');
      await _enter(tester, 'Tüketilen miktar (g)', '1');
      await tester.ensureVisible(find.text('Tüketimi hesapla'));
      await tester.tap(find.text('Tüketimi hesapla'));
      await tester.pumpAndSettle();
      expect(find.text('Tüketim önizlemesi'), findsOneWidget);
      expect(tester.takeException(), isNull);
    });
  }
}
