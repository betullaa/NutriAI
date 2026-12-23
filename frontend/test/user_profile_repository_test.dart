import 'dart:async';
import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:nutri_ai/models/daily_nutrition_goals.dart';
import 'package:nutri_ai/models/user_profile.dart';
import 'package:nutri_ai/services/local_user_profile_repository.dart';
import 'package:nutri_ai/services/user_profile_repository.dart';

final _profile = UserProfile(profileId: 'test-01', displayName: 'Örnek 🧪');

Matcher _failsWith(UserProfileStorageError reason) => throwsA(
  isA<UserProfileStorageException>().having((e) => e.reason, 'reason', reason),
);

final class _FakeStore implements UserProfileRecordStore {
  Object? record;
  bool failRead = false;
  bool failWrite = false;
  bool failRemove = false;
  int removals = 0;
  Completer<void>? startedWrite;
  Completer<void>? releaseWrite;

  @override
  Future<Object?> read() async {
    if (failRead) throw StateError('TEST_PRIVATE_PAYLOAD');
    return record;
  }

  @override
  Future<void> write(String json) async {
    if (failWrite) throw StateError('TEST_PRIVATE_PAYLOAD');
    startedWrite?.complete();
    await releaseWrite?.future;
    record = json;
  }

  @override
  Future<void> remove() async {
    if (failRemove) throw StateError('TEST_PRIVATE_PAYLOAD');
    removals++;
    record = null;
  }
}

void main() {
  late _FakeStore store;
  late UserProfileRepository repository;

  setUp(() {
    store = _FakeStore();
    repository = LocalUserProfileRepository.withStore(store);
  });

  test('missing profile reads as null and deletion is idempotent', () async {
    expect(await repository.read(), isNull);
    await repository.delete();
    expect(store.removals, 0);
  });

  test('a pending write does not block another record store', () async {
    final started = store.startedWrite = Completer<void>();
    final release = store.releaseWrite = Completer<void>();
    final write = repository.save(_profile);
    await started.future;
    final unrelated = LocalUserProfileRepository.withStore(_FakeStore());
    try {
      expect(
        await unrelated.read().timeout(const Duration(seconds: 1)),
        isNull,
      );
    } finally {
      release.complete();
      await write;
    }
  });

  test(
    'saves versioned JSON and reads it through a fresh repository',
    () async {
      await repository.save(_profile);
      expect(jsonDecode(store.record! as String), _profile.toJson());

      final reopened = LocalUserProfileRepository.withStore(store);
      expect((await reopened.read())?.toJson(), _profile.toJson());
      await reopened.save(_profile.copyWith(displayName: null));
      expect((await reopened.read())?.displayName, isNull);
      await reopened.delete();
      expect(await repository.read(), isNull);
    },
  );

  test('refuses to replace the identity of an existing profile', () async {
    await repository.save(_profile);
    await expectLater(
      repository.save(UserProfile(profileId: 'test-02')),
      _failsWith(UserProfileStorageError.differentProfileId),
    );
    expect((await repository.read())?.profileId, _profile.profileId);
  });

  test(
    'preserves malformed JSON, wrong record types and invalid fields',
    () async {
      for (final record in [
        '',
        '{"display_name":"TEST_PRIVATE_PAYLOAD"',
        42,
        '[]',
        '{"schema_version":1}',
        '{"schema_version":"1","profile_id":"test-01"}',
      ]) {
        store.record = record;
        await expectLater(
          repository.read(),
          _failsWith(UserProfileStorageError.corruptRecord),
        );
        await expectLater(
          repository.save(_profile),
          _failsWith(UserProfileStorageError.corruptRecord),
        );
        await expectLater(
          repository.delete(),
          _failsWith(UserProfileStorageError.corruptRecord),
        );
        expect(store.record, record);
      }
      expect(store.removals, 0);
    },
  );

  test('requires confirmation to remove an unsupported schema', () async {
    const record = '{"schema_version":3,"profile_id":"test-01"}';
    store.record = record;
    await expectLater(
      repository.read(),
      _failsWith(UserProfileStorageError.unsupportedSchema),
    );
    await expectLater(
      repository.save(_profile),
      _failsWith(UserProfileStorageError.unsupportedSchema),
    );
    await expectLater(
      repository.delete(),
      _failsWith(UserProfileStorageError.unsupportedSchema),
    );
    expect(store.record, record);
    await repository.delete(confirmUnreadable: true);
    expect(await repository.read(), isNull);
  });

  test(
    'reads a v1 profile without writing and upgrades only on save',
    () async {
      const record =
          '{"schema_version":1,"profile_id":"test-01","display_name":"Örnek"}';
      store.record = record;
      final existing = (await repository.read())!;
      expect(existing.profileId, 'test-01');
      expect(existing.displayName, 'Örnek');
      expect(existing.dailyGoals.toJson().values, everyElement(isNull));
      expect(store.record, record);
      await repository.save(
        existing.copyWith(
          dailyGoals: DailyNutritionGoals({DailyNutrient.protein: 12.5}),
        ),
      );
      final json = jsonDecode(store.record! as String) as Map<String, dynamic>;
      expect(json['schema_version'], 2);
      expect(json['profile_id'], 'test-01');
      expect(json['display_name'], 'Örnek');
      expect(
        (await repository.read())!.dailyGoals[DailyNutrient.protein],
        12.5,
      );
    },
  );

  test('allows explicit deletion of a corrupt record', () async {
    store.record = 'malformed';
    await repository.delete(confirmUnreadable: true);
    expect(store.removals, 1);
    expect(await repository.read(), isNull);
  });

  test('sanitizes storage errors and recovers after failures', () async {
    store.failRead = true;
    await expectLater(
      repository.read(),
      throwsA(
        isA<UserProfileStorageException>().having(
          (e) => e.toString(),
          'safe description',
          'UserProfileStorageException(unavailable)',
        ),
      ),
    );
    await expectLater(
      repository.delete(confirmUnreadable: true),
      _failsWith(UserProfileStorageError.unavailable),
    );
    expect(store.removals, 0);
    store.failRead = false;

    store.failWrite = true;
    await expectLater(
      repository.save(_profile),
      _failsWith(UserProfileStorageError.unavailable),
    );
    expect(await repository.read(), isNull);
    store.failWrite = false;
    await repository.save(_profile);

    store.failRemove = true;
    await expectLater(
      repository.delete(),
      _failsWith(UserProfileStorageError.unavailable),
    );
    expect((await repository.read())?.toJson(), _profile.toJson());
  });

  test(
    'serializes overlapping saves, read and delete across instances',
    () async {
      final other = LocalUserProfileRepository.withStore(store);
      final started = store.startedWrite = Completer<void>();
      final release = store.releaseWrite = Completer<void>();
      final save = repository.save(_profile);
      await started.future;

      final update = other.save(_profile.copyWith(displayName: 'Demo'));
      final read = repository.read();
      final deletion = other.delete();
      final afterDeletion = repository.read();
      expect(store.record, isNull);
      expect(store.removals, 0);

      store.startedWrite = null;
      store.releaseWrite = null;
      release.complete();
      await save;
      await update;
      expect((await read)?.displayName, 'Demo');
      await deletion;
      expect(await afterDeletion, isNull);
      expect(store.removals, 1);
    },
  );
}
