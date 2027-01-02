import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/testing.dart';
import 'package:nutri_ai/app/local_day.dart';
import 'package:nutri_ai/app/theme.dart';
import 'package:nutri_ai/main.dart';
import 'package:nutri_ai/models/meal_entry.dart';
import 'package:nutri_ai/screens/meal_history_screen.dart';
import 'package:nutri_ai/services/local_meal_repository.dart';
import 'package:nutri_ai/services/local_user_profile_repository.dart';
import 'package:nutri_ai/widgets/daily_intake_card.dart';

import 'support/intake_fixture.dart';

final class _Slot implements MealRecordStore, UserProfileRecordStore {
  _Slot(this.data);

  String? data;

  @override
  Future<String?> read() async => data;

  @override
  Future<void> write(String json) async => data = json;

  @override
  Future<void> remove() async => data = null;
}

void main() {
  for (final width in [320.0, 360.0, 390.0, 430.0, 768.0, 1120.0, 1920.0]) {
    for (final scale in [1.0, 2.0]) {
      testWidgets('beş ekran: $width piksel, metin ölçeği $scale', (
        tester,
      ) async {
        tester.view.devicePixelRatio = 1;
        tester.view.physicalSize = Size(width, 760);
        tester.view.padding = const FakeViewPadding(top: 24, bottom: 16);
        tester.platformDispatcher.textScaleFactorTestValue = scale;
        addTearDown(tester.view.resetDevicePixelRatio);
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetPadding);
        addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
        final today = DateTime.now();
        const name = 'Çağrı Şule Öztürk Çiğdem Işıl Ünal';
        const longFood =
            'Fıstıklı ve cevizli yöresel el açması şerbetli baklava';
        final meal = MealEntry.fromJson(
          intakeMeal('responsive-case', day: localDayKey(today)).toJson()
            ..['food_name_tr'] = longFood,
        );
        final meals = LocalMealRepository.withStore(
          _Slot(
            jsonEncode({
              'schema_version': 1,
              'entries': [meal.toJson()],
            }),
          ),
        );
        final profiles = LocalUserProfileRepository.withStore(
          _Slot(
            jsonEncode({
              'schema_version': 2,
              'profile_id': 'responsive-profile',
              'display_name': name,
              'daily_goals': {'energy_kcal': 1800},
            }),
          ),
        );
        final client = MockClient(
          (request) async => fail('Beklenmeyen HTTP isteği.'),
        );
        addTearDown(client.close);
        await tester.pumpWidget(
          MaterialApp(
            theme: NutriTheme.lightTheme,
            locale: NutriApp.locale,
            supportedLocales: NutriApp.supportedLocales,
            localizationsDelegates: NutriApp.localizationDelegates,
            home: NutriHomeScreen(
              httpClient: client,
              mealRepository: meals,
              profileRepository: profiles,
              now: () => today,
            ),
          ),
        );
        await tester.pumpAndSettle();

        Future<void> tap(Finder target) async {
          await tester.ensureVisible(target);
          await tester.pump();
          await tester.tap(target);
          await tester.pumpAndSettle();
        }

        Future<void> tab(String label) => tap(
          find.descendant(
            of: find.byType(NavigationBar),
            matching: find.text(label),
          ),
        );
        void noOverflow(String screen) =>
            expect(tester.takeException(), isNull, reason: screen);

        expect(find.text('Merhaba, $name! 👋'), findsOneWidget);
        expect(find.text('Enerji: 660,13 kcal'), findsOneWidget);
        expect(
          tester.getSize(find.byType(DailyIntakeCard)).width,
          lessThanOrEqualTo(768),
        );
        expect(
          tester.getSize(find.byType(NavigationBar)).width,
          lessThanOrEqualTo(768),
        );
        expect(find.byType(NavigationDestination), findsNWidgets(4));
        expect(
          tester.getTopLeft(find.text('NutriAI')).dy,
          greaterThanOrEqualTo(24),
        );
        noOverflow('Ana Sayfa');

        await tap(find.text('Beslenme geçmişi'));
        expect(find.text(longFood), findsOneWidget);
        noOverflow('Beslenme geçmişi');
        await tap(find.text('Tarih seç'));
        expect(find.byType(DatePickerDialog), findsOneWidget);
        noOverflow('Tarih seçici');
        await tap(find.text('İptal'));
        await tap(find.byTooltip('Öğünü sil: $longFood'));
        expect(find.text('Bu işlem geri alınamaz.'), findsOneWidget);
        noOverflow('Öğün silme onayı');
        await tap(find.text('Vazgeç'));
        expect((await meals.readAll()).single.entryId, meal.entryId);
        final route = tester.element(find.byType(MealHistoryScreen));
        Navigator.of(route).pop();
        await tester.pumpAndSettle();

        await tab('Analiz');
        expect(find.text('Fotoğraf ve tahmin'), findsOneWidget);
        expect(find.text('Manuel yemek seç'), findsOneWidget);
        noOverflow('Analiz');

        await tab('Profil');
        expect(find.text(name), findsOneWidget);
        expect(find.text('Enerji (kcal): 1800'), findsOneWidget);
        noOverflow('Profil');

        await tab('Sohbet');
        expect(find.text('NutriAI Asistan'), findsOneWidget);
        expect(
          tester.getSize(find.byTooltip('Mesaj gönder')).shortestSide,
          greaterThanOrEqualTo(48),
        );
        await tap(find.byTooltip('Tıbbi tavsiye uyarısı'));
        expect(find.byType(AlertDialog), findsOneWidget);
        noOverflow('Sohbet ve güvenlik penceresi');
        await tap(find.text('Kapat'));
        expect(find.byType(NavigationDestination), findsNWidgets(4));
      });
    }
  }
}
