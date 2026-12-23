import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/testing.dart';
import 'package:nutri_ai/main.dart';
import 'package:nutri_ai/models/meal_entry.dart';
import 'package:nutri_ai/services/local_user_profile_repository.dart';
import 'package:nutri_ai/services/meal_repository.dart';
import 'package:nutri_ai/widgets/daily_goals_summary.dart';
import 'package:nutri_ai/widgets/daily_intake_card.dart';

import 'support/intake_fixture.dart';

final class _Meals implements MealRepository {
  final days = <String>[];
  final entries = <MealEntry>[];
  Future<List<MealEntry>> Function(String day)? respond;

  @override
  Future<List<MealEntry>> readForDay(String day) async {
    days.add(day);
    return respond?.call(day) ??
        entries.where((meal) => meal.consumedOnLocal == day).toList();
  }

  @override
  Future<List<MealEntry>> readAll() async => entries;

  @override
  Future<void> save(MealEntry entry) async => entries.add(entry);

  @override
  Future<void> clear({required bool confirmed}) async =>
      throw UnimplementedError();

  @override
  Future<void> delete(String entryId, {required bool confirmed}) async =>
      throw UnimplementedError();
}

final class _ProfileSlot implements UserProfileRecordStore {
  _ProfileSlot(this.withProfile);

  final bool withProfile;

  @override
  Future<String?> read() async => withProfile
      ? jsonEncode({
          'profile_id': 'synthetic-profile',
          'schema_version': 2,
          'display_name': 'Örnek',
          'daily_goals': {'energy_kcal': 1800},
        })
      : null;

  @override
  Future<void> write(String json) async => throw UnimplementedError();

  @override
  Future<void> remove() async => throw UnimplementedError();
}

Finder _intake(String value) => find.descendant(
  of: find.byType(DailyIntakeCard),
  matching: find.text(value),
);

Future<void> _open(
  WidgetTester tester,
  _Meals meals,
  DateTime Function() now, {
  bool withProfile = false,
}) async {
  final client = MockClient(
    (request) async => fail('Beklenmeyen HTTP isteği.'),
  );
  addTearDown(client.close);
  await tester.pumpWidget(
    MaterialApp(
      home: NutriHomeScreen(
        mealRepository: meals,
        now: now,
        profileRepository: LocalUserProfileRepository.withStore(
          _ProfileSlot(withProfile),
        ),
        httpClient: client,
      ),
    ),
  );
}

void main() {
  testWidgets(
    'profileless home shows loading, a distinct empty day and saved values',
    (tester) async {
      final request = Completer<List<MealEntry>>();
      final meals = _Meals()..respond = (_) => request.future;
      DateTime now() => DateTime(2026, 12, 21, 13);
      await _open(tester, meals, now);
      expect(_intake('Bugünkü tüketim yükleniyor…'), findsOneWidget);
      expect(find.byType(DailyGoalsSummary), findsNothing);
      request.complete([]);
      await tester.pumpAndSettle();
      expect(_intake('Öğün kaydedilmedi'), findsOneWidget);
      expect(_intake('Enerji: 0 kcal'), findsNothing);
      meals.respond = null;
      await meals.save(intakeMeal('test-1', availableCarbohydrate: 1.25));
      await meals.save(intakeMeal('test-2'));
      await tester.tap(find.text('Analiz'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Ana Sayfa'));
      await tester.pumpAndSettle();
      expect(meals.days, ['2026-12-21', '2026-12-21']);
      expect(_intake('Kaydedilen öğün: 2'), findsOneWidget);
      expect(_intake('Enerji: 1320,25 kcal'), findsOneWidget);
      expect(_intake('Yağ: 0 g'), findsOneWidget);
      expect(_intake('Lif: 0,01 g’den az'), findsOneWidget);
      expect(
        _intake('Kullanılabilir karbonhidrat: 1,25 g · Kısmi toplam'),
        findsOneWidget,
      );
      expect(
        _intake('Kısmi toplam, yalnızca değeri bilinen öğünleri içerir.'),
        findsOneWidget,
      );
    },
  );

  testWidgets(
    'targets stay independent and failed refresh hides previous totals',
    (tester) async {
      final meals = _Meals()..entries.add(intakeMeal('test-1'));
      await _open(
        tester,
        meals,
        () => DateTime(2026, 12, 21, 13),
        withProfile: true,
      );
      await tester.pumpAndSettle();
      final goal = find.descendant(
        of: find.byType(DailyGoalsSummary),
        matching: find.text('Enerji (kcal): 1800'),
      );
      expect(goal, findsOneWidget);
      expect(_intake('Enerji: 660,13 kcal'), findsOneWidget);
      expect(_intake('Kullanılabilir karbonhidrat: Veri yok'), findsOneWidget);
      meals.respond = (_) async =>
          throw const MealStorageException(MealStorageError.unavailable);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();
      expect(_intake('Bugünkü tüketim yüklenemedi.'), findsOneWidget);
      expect(_intake('Enerji: 660,13 kcal'), findsNothing);
      expect(_intake('Öğün kaydedilmedi'), findsNothing);
      expect(goal, findsOneWidget);
      meals.respond = null;
      final retry = _intake('Tekrar dene');
      await tester.ensureVisible(retry);
      await tester.pump();
      await tester.tap(retry);
      await tester.pumpAndSettle();
      expect(_intake('Enerji: 660,13 kcal'), findsOneWidget);
      expect(goal, findsOneWidget);
    },
  );

  testWidgets(
    'midnight and app resume load the current day and ignore old responses',
    (tester) async {
      var time = DateTime(2026, 12, 21, 23, 59, 58);
      final old = Completer<List<MealEntry>>();
      final meals = _Meals()
        ..respond = (day) {
          if (day == '2026-12-21') return old.future;
          return Future.value([intakeMeal('fresh', day: day, energy: 42)]);
        };
      await _open(tester, meals, () => time);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      expect(meals.days, ['2026-12-21']);
      time = DateTime(2026, 12, 22);
      await tester.pump(const Duration(seconds: 2));
      await tester.pumpAndSettle();
      expect(_intake('22 Aralık 2026'), findsOneWidget);
      expect(_intake('Enerji: 42 kcal'), findsOneWidget);
      old.complete([intakeMeal('old')]);
      await tester.pumpAndSettle();
      expect(_intake('Enerji: 660,13 kcal'), findsNothing);
      time = DateTime(2026, 12, 23, 12);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();
      expect(meals.days, ['2026-12-21', '2026-12-22', '2026-12-23']);
      expect(_intake('23 Aralık 2026'), findsOneWidget);
    },
  );

  testWidgets('a read finishing after disposal does not update the widget', (
    tester,
  ) async {
    final result = Completer<List<MealEntry>>();
    final meals = _Meals()..respond = (_) => result.future;
    await _open(tester, meals, () => DateTime(2026, 12, 21));
    await tester.pumpWidget(const SizedBox.shrink());
    result.complete([intakeMeal('test-1')]);
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
  });
}
