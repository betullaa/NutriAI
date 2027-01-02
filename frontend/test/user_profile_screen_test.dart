import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:nutri_ai/app/theme.dart';
import 'package:nutri_ai/main.dart';
import 'package:nutri_ai/models/daily_nutrition_goals.dart';
import 'package:nutri_ai/models/user_profile.dart';
import 'package:nutri_ai/screens/user_profile_screen.dart';
import 'package:nutri_ai/services/user_profile_repository.dart';

final _original = UserProfile(profileId: 'sentetik-01', displayName: 'Örnek');
final _nameField = find.byKey(const ValueKey('profile-display-name'));

Finder _goalField(DailyNutrient nutrient) => find.byKey(ValueKey(nutrient));

Future<void> _enter(WidgetTester tester, Finder field, String value) async {
  await tester.ensureVisible(field);
  await tester.enterText(field, value);
  await tester.pumpAndSettle();
}

final class _Repository implements UserProfileRepository {
  UserProfile? stored;
  UserProfileStorageError? readError;
  bool failSave = false;
  bool failDelete = false;
  final readGate = Completer<void>();
  Completer<void>? saveGate;
  Completer<void>? deleteGate;
  final attempts = <UserProfile>[];
  int reads = 0;
  int deletions = 0;
  final deletionConfirmations = <bool>[];

  _Repository({this.stored, this.readError, bool delayRead = false}) {
    if (!delayRead) readGate.complete();
  }

  @override
  Future<UserProfile?> read() async {
    reads++;
    await readGate.future;
    if (readError case final reason?) throw UserProfileStorageException(reason);
    return stored;
  }

  @override
  Future<void> save(UserProfile profile) async {
    attempts.add(profile);
    await saveGate?.future;
    if (failSave) {
      throw const UserProfileStorageException(
        UserProfileStorageError.unavailable,
      );
    }
    stored = profile;
  }

  @override
  Future<void> delete({bool confirmUnreadable = false}) async {
    deletionConfirmations.add(confirmUnreadable);
    await deleteGate?.future;
    if (failDelete) {
      throw const UserProfileStorageException(
        UserProfileStorageError.unavailable,
      );
    }
    deletions++;
    readError = null;
    stored = null;
  }
}

Widget _app(_Repository repository) => MaterialApp(
  theme: NutriTheme.lightTheme,
  locale: NutriApp.locale,
  supportedLocales: NutriApp.supportedLocales,
  localizationsDelegates: NutriApp.localizationDelegates,
  home: NutriHomeScreen(profileRepository: repository),
);

Future<void> _tab(WidgetTester tester, String label) async {
  await tester.tap(
    find.descendant(of: find.byType(NavigationBar), matching: find.text(label)),
  );
  await tester.pump();
}

Future<void> _tap(WidgetTester tester, String label) async {
  final button = find.text(label);
  await tester.ensureVisible(button);
  await tester.tap(button);
  await tester.pumpAndSettle();
}

Future<void> _openDeleteDialog(WidgetTester tester) async {
  final button = find.text('Profili sil');
  await tester.ensureVisible(button);
  await tester.tap(button);
  await tester.pump();
  await tester.pump(const Duration(milliseconds: 300));
  expect(find.text('Profil silinsin mi?'), findsOneWidget);
}

void main() {
  for (final (width, scale) in [(320.0, 2.0), (390.0, 2.0), (430.0, 2.0), (1120.0, 1.0)]) {
    testWidgets('profil yerleşimi $width piksel ve $scale metin ölçeği', (
      tester,
    ) async {
      tester.view.devicePixelRatio = 1;
      tester.view.physicalSize = Size(width, 760);
      tester.platformDispatcher.textScaleFactorTestValue = scale;
      addTearDown(tester.view.resetDevicePixelRatio);
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
      addTearDown(tester.view.resetViewInsets);
      const name = 'Çağrı Işıl Gökçe Öztürk Ünal Çiğdem Şener';
      final profile = UserProfile(
        profileId: 'synthetic-layout',
        displayName: name,
      );
      final repository = _Repository(stored: profile);
      await tester.pumpWidget(_app(repository));
      await _tab(tester, 'Profil');
      await tester.pumpAndSettle();
      final screen = find.byType(UserProfileScreen);
      final nameText = find.descendant(of: screen, matching: find.text(name));
      final summary = find.ancestor(of: nameText, matching: find.byType(Card));
      expect(summary, findsOneWidget);
      expect(tester.getSize(summary).width, lessThanOrEqualTo(768));
      expect(tester.getCenter(summary).dx, closeTo(width / 2, 1));
      expect(
        find.descendant(of: summary, matching: find.text('Düzenle')),
        findsOneWidget,
      );
      expect(find.text('Henüz günlük hedef belirlenmedi.'), findsOneWidget);
      expect(find.textContaining(': Belirlenmedi'), findsNothing);
      await _tap(tester, 'Hedefleri düzenle');
      final energy = _goalField(DailyNutrient.energy);
      final input = find.descendant(
        of: energy,
        matching: find.byType(EditableText),
      );
      expect(tester.widget<EditableText>(input).focusNode.hasFocus, isTrue);
      tester.view.viewInsets = const FakeViewPadding(bottom: 220);
      await tester.pumpAndSettle();
      await _enter(tester, energy, '123,5');
      expect(find.text('Profil bilgisi'), findsOneWidget);
      expect(find.textContaining('Hedefler isteğe bağlıdır.'), findsOneWidget);
      await _tap(tester, 'Kaydet');
      tester.view.resetViewInsets();
      await tester.pumpAndSettle();
      expect(repository.stored!.dailyGoals[DailyNutrient.energy], 123.5);
      expect(repository.stored!.profileId, profile.profileId);
      expect(find.text('Enerji (kcal): 123,5'), findsOneWidget);
      expect(tester.takeException(), isNull);
    });
  }

  testWidgets('loads at startup and shows loading on the profile tab', (
    tester,
  ) async {
    final repository = _Repository(stored: _original, delayRead: true);
    await tester.pumpWidget(_app(repository));
    expect(repository.reads, 1);
    await _tab(tester, 'Profil');
    expect(find.byType(LinearProgressIndicator), findsOneWidget);
    repository.readGate.complete();
    await tester.pumpAndSettle();
    expect(find.text('Örnek'), findsOneWidget);
    expect(find.text('Düzenle'), findsOneWidget);
    await _tab(tester, 'Ana Sayfa');
    await _tab(tester, 'Profil');
    expect(repository.reads, 1);
  });

  testWidgets('creates a profile with no name and a random local ID', (
    tester,
  ) async {
    final repository = _Repository();
    await tester.pumpWidget(_app(repository));
    await _tab(tester, 'Profil');
    await _tap(tester, 'Profil oluştur');
    await _enter(tester, _nameField, '   ');
    await _tap(tester, 'Kaydet');
    expect(repository.stored!.profileId, matches(r'^[0-9a-f]{32}$'));
    expect(repository.stored!.displayName, isNull);
    expect(find.text('Profil kaydedildi.'), findsOneWidget);
  });

  testWidgets('validates and edits Turkish text on a narrow screen', (
    tester,
  ) async {
    tester.view.devicePixelRatio = 1;
    tester.view.physicalSize = const Size(300, 440);
    addTearDown(tester.view.resetDevicePixelRatio);
    addTearDown(tester.view.resetPhysicalSize);
    final repository = _Repository(stored: _original);
    await tester.pumpWidget(_app(repository));
    await _tab(tester, 'Profil');
    await _tap(tester, 'Düzenle');
    await _enter(tester, _nameField, 'ş' * 51);
    await _tap(tester, 'Kaydet');
    expect(find.text('En fazla 50 karakter gir.'), findsOneWidget);
    expect(repository.attempts, isEmpty);
    await _enter(tester, _nameField, ' Çığ Örneği ');
    await _tap(tester, 'Kaydet');
    expect(find.text('Çığ Örneği'), findsOneWidget);
    expect(repository.stored!.profileId, _original.profileId);
    expect(tester.takeException(), isNull);
  });

  testWidgets(
    'blocks a duplicate save and keeps the last saved profile on failure',
    (tester) async {
      final repository = _Repository(stored: _original)
        ..failSave = true
        ..saveGate = Completer<void>();
      await tester.pumpWidget(_app(repository));
      await _tab(tester, 'Profil');
      await _tap(tester, 'Düzenle');
      await _enter(tester, _nameField, 'Taslak');
      final save = find.widgetWithText(FilledButton, 'Kaydet');
      await tester.ensureVisible(save);
      await tester.tap(save);
      await tester.tap(save);
      await tester.pump();
      expect(tester.widget<FilledButton>(save).onPressed, isNull);
      expect(repository.attempts, hasLength(1));
      repository.saveGate!.complete();
      await tester.pumpAndSettle();
      expect(
        find.text('Profil kaydedilemedi. Tekrar deneyebilirsin.'),
        findsOneWidget,
      );
      expect(find.text('Taslak'), findsOneWidget);
      expect(repository.stored, same(_original));
      await _tap(tester, 'İptal');
      expect(find.text('Örnek'), findsOneWidget);
      expect(find.text('Taslak'), findsNothing);
    },
  );

  testWidgets('ignores a stale read after the repository changes', (
    tester,
  ) async {
    final stale = _Repository(stored: _original, delayRead: true);
    final current = _Repository();
    await tester.pumpWidget(_app(stale));
    await _tab(tester, 'Profil');
    await tester.pumpWidget(_app(current));
    await tester.pumpAndSettle();
    stale.readGate.complete();
    await tester.pumpAndSettle();
    expect(find.text('Profil oluştur'), findsOneWidget);
    expect(find.text('Örnek'), findsNothing);
    expect(tester.takeException(), isNull);
  });

  testWidgets('home remains usable during load and shows saved targets', (
    tester,
  ) async {
    final saved = _original.copyWith(
      dailyGoals: DailyNutritionGoals({
        DailyNutrient.energy: 123.5,
        DailyNutrient.fiber: 0,
      }),
    );
    final repository = _Repository(stored: saved, delayRead: true);
    await tester.pumpWidget(_app(repository));
    expect(find.text('MERHABA! 👋'), findsOneWidget);
    expect(find.text('Günlük beslenme hedefleri'), findsNothing);
    await _tab(tester, 'Analiz');
    expect(find.text('Galeriden Fotoğraf Seç'), findsOneWidget);
    await _tab(tester, 'Ana Sayfa');
    repository.readGate.complete();
    await tester.pumpAndSettle();
    expect(find.text('Merhaba, Örnek! 👋'), findsOneWidget);
    expect(find.text('Enerji (kcal): 123,5'), findsOneWidget);
    expect(find.text('Protein (g): Belirlenmedi'), findsOneWidget);
    expect(find.text('Toplam karbonhidrat (g): Belirlenmedi'), findsOneWidget);
    expect(find.text('Yağ (g): Belirlenmedi'), findsOneWidget);
    expect(find.text('Lif (g): Belirlenmedi'), findsOneWidget);
    expect(repository.stored!.dailyGoals[DailyNutrient.fiber], 0);
  });

  testWidgets('storage unavailability leaves other tabs usable', (
    tester,
  ) async {
    final repository = _Repository(
      readError: UserProfileStorageError.unavailable,
    );
    await tester.pumpWidget(_app(repository));
    await tester.pumpAndSettle();
    expect(find.text('MERHABA! 👋'), findsOneWidget);
    await _tab(tester, 'Profil');
    expect(
      find.text('Profil yüklenemedi. Tekrar deneyebilirsin.'),
      findsOneWidget,
    );
    expect(find.text('Profili sıfırla'), findsNothing);
    await _tab(tester, 'Analiz');
    expect(find.text('Galeriden Fotoğraf Seç'), findsOneWidget);
  });

  testWidgets('home changes only after a successful save and preserves zero', (
    tester,
  ) async {
    final saved = _original.copyWith(
      dailyGoals: DailyNutritionGoals({
        DailyNutrient.energy: 123,
        DailyNutrient.fiber: 0,
      }),
    );
    final repository = _Repository(stored: saved);
    await tester.pumpWidget(_app(repository));
    await _tab(tester, 'Profil');
    await _tap(tester, 'Düzenle');
    await _enter(tester, _nameField, 'Taslak');
    await _enter(tester, _goalField(DailyNutrient.energy), '456');
    await tester.pumpAndSettle();
    await _tap(tester, 'İptal');
    await _tab(tester, 'Ana Sayfa');
    expect(find.text('Merhaba, Örnek! 👋'), findsOneWidget);
    expect(find.text('Enerji (kcal): 123'), findsOneWidget);

    await _tab(tester, 'Profil');
    await _tap(tester, 'Düzenle');
    await _enter(tester, _nameField, 'Yeni Örnek');
    await _enter(tester, _goalField(DailyNutrient.energy), '456');
    await tester.pumpAndSettle();
    repository.failSave = true;
    await _tap(tester, 'Kaydet');
    await _tab(tester, 'Ana Sayfa');
    expect(find.text('Merhaba, Örnek! 👋'), findsOneWidget);
    expect(find.text('Enerji (kcal): 123'), findsOneWidget);

    await _tab(tester, 'Profil');
    repository.failSave = false;
    final saveGate = repository.saveGate = Completer<void>();
    final save = find.text('Kaydet');
    await tester.ensureVisible(save);
    await tester.tap(save);
    await tester.pump();
    await _tab(tester, 'Ana Sayfa');
    expect(find.text('Merhaba, Örnek! 👋'), findsOneWidget);
    saveGate.complete();
    await tester.pumpAndSettle();
    expect(find.text('Merhaba, Yeni Örnek! 👋'), findsOneWidget);
    expect(find.text('Enerji (kcal): 456'), findsOneWidget);
    expect(find.text('Lif (g): Belirlenmedi'), findsOneWidget);
    expect(repository.stored!.dailyGoals[DailyNutrient.fiber], 0);
    expect(repository.reads, 1);
  });

  testWidgets('deletion waits for confirmation and clears profile and draft', (
    tester,
  ) async {
    final repository = _Repository(
      stored: _original.copyWith(
        dailyGoals: DailyNutritionGoals({DailyNutrient.energy: 123}),
      ),
    );
    await tester.pumpWidget(_app(repository));
    await _tab(tester, 'Profil');
    expect(find.textContaining('şifreleme garantisi'), findsOneWidget);
    await _tap(tester, 'Düzenle');
    await _enter(tester, _nameField, 'Silinecek taslak');
    await tester.pumpAndSettle();
    await _openDeleteDialog(tester);
    await _tap(tester, 'Vazgeç');
    expect(repository.deletionConfirmations, isEmpty);
    expect(find.text('Silinecek taslak'), findsOneWidget);

    final gate = repository.deleteGate = Completer<void>();
    await _openDeleteDialog(tester);
    await tester.tap(find.text('Kaydı sil'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 300));
    expect(repository.deletionConfirmations, [false]);
    expect(
      tester
          .widget<FilledButton>(find.widgetWithText(FilledButton, 'Kaydet'))
          .onPressed,
      isNull,
    );
    await _tab(tester, 'Ana Sayfa');
    expect(find.text('Merhaba, Örnek! 👋'), findsOneWidget);
    expect(find.text('Enerji (kcal): 123'), findsOneWidget);
    gate.complete();
    await tester.pumpAndSettle();
    expect(repository.stored, isNull);
    expect(find.text('MERHABA! 👋'), findsOneWidget);
    expect(find.text('Günlük beslenme hedefleri'), findsNothing);

    await _tab(tester, 'Profil');
    expect(find.text('Profil silindi.'), findsOneWidget);
    await _tap(tester, 'Profil oluştur');
    expect(tester.widget<TextFormField>(_nameField).controller!.text, isEmpty);
    expect(
      tester
          .widget<TextFormField>(_goalField(DailyNutrient.energy))
          .controller!
          .text,
      isEmpty,
    );
    await _tap(tester, 'Kaydet');
    expect(repository.stored!.profileId, isNot(_original.profileId));
    expect(repository.stored!.dailyGoals.toJson().values, everyElement(isNull));
  });

  testWidgets('failed deletion retains the saved profile and editor draft', (
    tester,
  ) async {
    final repository = _Repository(stored: _original)..failDelete = true;
    await tester.pumpWidget(_app(repository));
    await _tab(tester, 'Profil');
    await _tap(tester, 'Düzenle');
    await _enter(tester, _nameField, 'Taslak');
    await tester.pumpAndSettle();
    await _openDeleteDialog(tester);
    await _tap(tester, 'Kaydı sil');
    expect(
      find.text('Profil silinemedi. Tekrar deneyebilirsin.'),
      findsOneWidget,
    );
    expect(find.text('Taslak'), findsOneWidget);
    expect(repository.stored, same(_original));
    await _tab(tester, 'Ana Sayfa');
    expect(find.text('Merhaba, Örnek! 👋'), findsOneWidget);
  });

  for (final reason in [
    UserProfileStorageError.corruptRecord,
    UserProfileStorageError.unsupportedSchema,
  ]) {
    testWidgets('requires confirmation to reset ${reason.name}', (
      tester,
    ) async {
      final repository = _Repository(readError: reason);
      await tester.pumpWidget(_app(repository));
      await _tab(tester, 'Profil');
      await tester.tap(find.text('Profili sıfırla'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 300));
      await tester.tap(find.text('Vazgeç'));
      await tester.pumpAndSettle();
      expect(repository.deletions, 0);

      await tester.tap(find.text('Profili sıfırla'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 300));
      await _tap(tester, 'Kaydı sil');
      expect(repository.deletions, 1);
      expect(repository.deletionConfirmations, [true]);
      expect(find.text('Profil kaydı sıfırlandı.'), findsOneWidget);
      expect(find.text('Profil oluştur'), findsOneWidget);
    });
  }

  testWidgets('saves, restores, edits and clears individual manual targets', (
    tester,
  ) async {
    final repository = _Repository(stored: _original);
    await tester.pumpWidget(_app(repository));
    await _tab(tester, 'Profil');
    await _tap(tester, 'Düzenle');
    final energy = _goalField(DailyNutrient.energy);
    final protein = _goalField(DailyNutrient.protein);
    final fiber = _goalField(DailyNutrient.fiber);
    await _enter(tester, energy, '123,5');
    await _enter(tester, protein, '12.25');
    await _enter(tester, fiber, '0');
    await _tap(tester, 'Kaydet');
    expect(repository.stored!.dailyGoals[DailyNutrient.energy], 123.5);
    expect(repository.stored!.dailyGoals[DailyNutrient.protein], 12.25);
    expect(repository.stored!.dailyGoals[DailyNutrient.fiber], 0);
    expect(
      repository.stored!.dailyGoals[DailyNutrient.totalCarbohydrate],
      isNull,
    );
    expect(find.text('Enerji (kcal): 123,5'), findsOneWidget);
    await _tap(tester, 'Düzenle');
    expect(find.text('123,5'), findsOneWidget);
    await _enter(tester, energy, '  ');
    await _enter(tester, protein, '20');
    await _tap(tester, 'Kaydet');
    expect(repository.stored!.dailyGoals[DailyNutrient.energy], isNull);
    expect(repository.stored!.dailyGoals[DailyNutrient.protein], 20);
    expect(repository.stored!.dailyGoals[DailyNutrient.fiber], 0);
    await _tap(tester, 'Düzenle');
    await _tap(tester, 'Hedef alanlarını temizle');
    await _tap(tester, 'Kaydet');
    expect(repository.stored!.dailyGoals.toJson().values, everyElement(isNull));
    expect(repository.stored!.profileId, _original.profileId);
    expect(find.text('Henüz günlük hedef belirlenmedi.'), findsOneWidget);
    expect(find.text('Lif (g): Belirlenmedi'), findsNothing);
  });

  testWidgets(
    'rejects invalid inputs and keeps saved goals on a failed write',
    (tester) async {
      final original = _original.copyWith(
        dailyGoals: DailyNutritionGoals({DailyNutrient.fat: 7}),
      );
      final repository = _Repository(stored: original)..failSave = true;
      await tester.pumpWidget(_app(repository));
      await _tab(tester, 'Profil');
      await _tap(tester, 'Düzenle');
      final field = _goalField(DailyNutrient.fat);
      for (final input in ['-1', 'abc', 'NaN', 'Infinity', '1e999']) {
        await _enter(tester, field, input);
        await _tap(tester, 'Kaydet');
        expect(
          find.text('Sıfır veya pozitif, sonlu bir sayı gir.'),
          findsOneWidget,
        );
      }
      expect(repository.attempts, isEmpty);
      await _enter(tester, field, '8');
      await _tap(tester, 'Kaydet');
      expect(
        find.text('Profil kaydedilemedi. Tekrar deneyebilirsin.'),
        findsOneWidget,
      );
      expect(repository.stored, same(original));
      await _tap(tester, 'İptal');
      expect(find.text('Yağ (g): 7'), findsOneWidget);
    },
  );
}
