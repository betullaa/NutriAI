import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:nutri_ai/models/daily_nutrition_goals.dart';
import 'package:nutri_ai/models/user_profile.dart';

const _profileId = 'test_profile-01';
const _requiredJson = {'profile_id': _profileId, 'schema_version': 1};

void main() {
  test('creates a profile with a trimmed name and the current schema', () {
    final profile = UserProfile(profileId: _profileId, displayName: ' Demo ');
    expect(profile.profileId, _profileId);
    expect(profile.schemaVersion, 2);
    expect(profile.displayName, 'Demo');
  });

  test('accepts an omitted or null display name', () {
    expect(UserProfile(profileId: _profileId).displayName, isNull);
    expect(UserProfile.fromJson(_requiredJson).displayName, isNull);
    expect(
      UserProfile.fromJson({
        ..._requiredJson,
        'display_name': null,
      }).displayName,
      isNull,
    );
  });

  test('normalizes empty and whitespace-only names to null', () {
    for (final value in ['', ' \t\n\u00a0 ']) {
      final profile = UserProfile(profileId: _profileId, displayName: value);
      expect(profile.displayName, isNull);
      expect(profile.toJson()['display_name'], isNull);
      expect(
        UserProfile.fromJson({
          ..._requiredJson,
          'display_name': value,
        }).displayName,
        isNull,
      );
    }
  });

  test('preserves Turkish and Unicode text', () {
    const name = 'ÇĞİÖŞÜ çğıöşü 🧪';
    final profile = UserProfile(profileId: _profileId, displayName: ' $name ');
    expect(profile.displayName, name);
  });

  test('counts the name limit in Unicode code points after trimming', () {
    final maxName = '🧪' * 50;
    expect(
      UserProfile(profileId: _profileId, displayName: ' $maxName ').displayName,
      maxName,
    );
    expect(
      () => UserProfile(profileId: _profileId, displayName: '${maxName}a'),
      throwsFormatException,
    );
    expect(
      () => UserProfile.fromJson({..._requiredJson, 'display_name': 'a' * 51}),
      throwsFormatException,
    );
  });

  test('rejects invalid JSON types without echoing the supplied value', () {
    final invalidInputs = [
      null,
      [],
      'sentetik',
      {..._requiredJson, 'profile_id': 42},
      {..._requiredJson, 'schema_version': '1'},
      {..._requiredJson, 'schema_version': true},
      {
        ..._requiredJson,
        'display_name': ['TEST_icerik'],
      },
    ];
    for (final input in invalidInputs) {
      expect(
        () => UserProfile.fromJson(input),
        throwsA(
          isA<FormatException>().having(
            (error) => error.source,
            'source',
            isNull,
          ),
        ),
      );
    }
  });

  test('rejects missing required fields', () {
    expect(
      () => UserProfile.fromJson({'schema_version': 1}),
      throwsFormatException,
    );
    expect(
      () => UserProfile.fromJson({'profile_id': _profileId}),
      throwsFormatException,
    );
  });

  test('validates identifier characters and length', () {
    for (final invalidId in [
      '',
      ' ',
      'x y',
      'x/y',
      'x\n',
      '-x',
      'xş',
      'a' * 65,
    ]) {
      expect(() => UserProfile(profileId: invalidId), throwsFormatException);
      expect(
        () => UserProfile.fromJson({..._requiredJson, 'profile_id': invalidId}),
        throwsFormatException,
      );
    }
    for (final validId in ['a', 'a' * 64]) {
      expect(UserProfile(profileId: validId).profileId, validId);
    }
  });

  test('rejects unsupported schema versions', () {
    for (final version in [-1, 0, 3]) {
      expect(
        () =>
            UserProfile.fromJson({..._requiredJson, 'schema_version': version}),
        throwsFormatException,
      );
    }
  });

  test('round-trips through JSON with snake_case field names', () {
    final profile = UserProfile(profileId: _profileId, displayName: 'Örnek 🧪');
    final json = {
      ..._requiredJson,
      'schema_version': 2,
      'display_name': 'Örnek 🧪',
      'daily_goals': {
        'energy_kcal': null,
        'protein_g': null,
        'total_carbohydrate_g': null,
        'fat_g': null,
        'fiber_g': null,
      },
    };
    expect(profile.toJson(), json);
    final restored = UserProfile.fromJson(
      jsonDecode(jsonEncode(profile.toJson())),
    );
    expect(restored.toJson(), json);
  });

  test('copyWith preserves omitted values and validates edited values', () {
    final profile = UserProfile(profileId: _profileId, displayName: 'Örnek');
    expect(profile.copyWith().displayName, 'Örnek');
    expect(profile.copyWith(displayName: ' Demo ').displayName, 'Demo');
    expect(profile.displayName, 'Örnek');
    expect(() => profile.copyWith(displayName: 42), throwsFormatException);
    expect(
      () => profile.copyWith(displayName: 'a' * 51),
      throwsFormatException,
    );
  });

  test('copyWith explicitly clears the optional name', () {
    final profile = UserProfile(profileId: _profileId, displayName: 'Örnek');
    expect(profile.copyWith(displayName: null).displayName, isNull);
    expect(profile.copyWith(displayName: ' ').displayName, isNull);
  });

  test('copyWith retains the original identifier and schema', () {
    final profile = UserProfile(profileId: _profileId, displayName: 'Örnek');
    final edited = profile.copyWith(displayName: 'Demo');
    expect(edited.profileId, profile.profileId);
    expect(edited.schemaVersion, profile.schemaVersion);
  });

  test('keeps five manual goals separate and preserves them on name edits', () {
    final values = {
      DailyNutrient.energy: 321.5,
      DailyNutrient.protein: 12,
      DailyNutrient.totalCarbohydrate: 23.75,
      DailyNutrient.fat: 0,
      DailyNutrient.fiber: 3.25,
    };
    final goals = DailyNutritionGoals(values);
    values[DailyNutrient.energy] = 999;
    final profile = UserProfile(profileId: _profileId, dailyGoals: goals);
    final edited = profile.copyWith(displayName: 'Demo');
    final restored = UserProfile.fromJson(
      jsonDecode(jsonEncode(edited.toJson())),
    );
    expect(restored.dailyGoals.toJson(), {
      'energy_kcal': 321.5,
      'protein_g': 12,
      'total_carbohydrate_g': 23.75,
      'fat_g': 0,
      'fiber_g': 3.25,
    });
    expect(
      restored
          .copyWith(dailyGoals: DailyNutritionGoals.empty)
          .dailyGoals[DailyNutrient.energy],
      isNull,
    );
  });

  test('rejects invalid goal values and goal JSON types', () {
    for (final value in [
      -1,
      double.nan,
      double.infinity,
      double.negativeInfinity,
    ]) {
      expect(
        () => DailyNutritionGoals({DailyNutrient.fiber: value}),
        throwsFormatException,
      );
    }
    for (final value in [
      [],
      {'energy_kcal': '20'},
      {'fat_g': true},
      {'protein_g': -0.5},
      {'fiber_g': double.infinity},
    ]) {
      expect(
        () => UserProfile.fromJson({
          ..._requiredJson,
          'schema_version': 2,
          'daily_goals': value,
        }),
        throwsFormatException,
      );
    }
  });
}
