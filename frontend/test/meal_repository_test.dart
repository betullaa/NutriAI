import 'dart:async';
import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:nutri_ai/models/meal_entry.dart';
import 'package:nutri_ai/models/user_profile.dart';
import 'package:nutri_ai/services/local_meal_repository.dart';
import 'package:nutri_ai/services/local_user_profile_repository.dart';
import 'package:nutri_ai/services/meal_repository.dart';

final class _MemorySlot implements MealRecordStore, UserProfileRecordStore {
  _MemorySlot(this.values, this.key);

  final Map<String, Object?> values;
  final String key;
  bool failRead = false;
  bool failWrite = false;
  bool failRemove = false;
  int writes = 0;
  Completer<void>? writing;
  Completer<void>? releaseWrite;

  Object? get raw => values[key];
  set raw(Object? value) => values[key] = value;

  @override
  Future<Object?> read() async {
    if (failRead) throw StateError('TEST_PRIVATE_PAYLOAD');
    return raw;
  }

  @override
  Future<void> write(String json) async {
    if (failWrite) throw StateError('TEST_PRIVATE_PAYLOAD');
    final started = writing;
    writing = null;
    started?.complete();
    await releaseWrite?.future;
    writes++;
    raw = json;
  }

  @override
  Future<void> remove() async {
    if (failRemove) throw StateError('TEST_PRIVATE_PAYLOAD');
    values.remove(key);
  }
}

MealEntry _meal(
  String id, {
  String day = '2026-12-21',
  String recorded = '2026-12-22T01:00:00Z',
  num energy = 660.125,
}) => MealEntry.fromJson({
  'schema_version': 1,
  'entry_id': id,
  'food_id': 'baklava',
  'profile_id': 'baklava_fixture',
  'food_name_tr': 'Baklava',
  'food_name_en': 'Baklava',
  'profile_name_tr': 'Fıstıklı örnek',
  'profile_name_en': 'Pistachio fixture',
  'portion_g': 150.125,
  'nutrients': {
    'energy_kcal': energy,
    'protein_g': 1.23456789,
    'carbs_total_g': 5,
    'carbs_available_g': null,
    'fat_g': 0,
    'fiber_g': 2,
  },
  'catalog_version': 'fixture-v1',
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
  'recorded_at_utc': recorded,
  'consumed_on_local': day,
  'meal_category': null,
});

Matcher _reason(MealStorageError reason) => throwsA(
  isA<MealStorageException>().having((error) => error.reason, 'reason', reason),
);

Iterable<String> _ids(List<MealEntry> entries) =>
    entries.map((entry) => entry.entryId);

void main() {
  late _MemorySlot slot;
  late MealRepository repository;

  setUp(() {
    slot = _MemorySlot({}, 'nutriai.meal_history');
    repository = LocalMealRepository.withStore(slot);
  });

  test(
    'catalog and manual records share storage, reload and delete safely',
    () async {
      final mixed = repository as MixedMealRepository;
      final catalog = _meal('catalog_1');
      final manual = ManualMealEntry(
        entryId: 'manual_1',
        productName: 'Sentetik ürün',
        amount: 200,
        amountUnit: ManualAmountUnit.milliliter,
        nutrients: ManualNutrients(energyKcal: 120, proteinG: 0),
        recordedAtUtc: DateTime.utc(2026, 12, 23),
        consumedOnLocal: '2026-12-22',
        confirmed: true,
      );
      await mixed.saveRecord(catalog);
      await mixed.saveRecord(manual);
      await mixed.saveRecord(manual);
      final reloaded = LocalMealRepository.withStore(slot);
      final all = await reloaded.readRecords();
      expect(all.map((entry) => entry.entryId), ['manual_1', 'catalog_1']);
      expect(all.first.sourceType, MealSourceType.userEntered);
      expect((all.first as ManualMealEntry).nutrients.proteinG, 0);
      expect((all.first as ManualMealEntry).nutrients.fiberG, isNull);
      expect(
        (all.first as ManualMealEntry).amountUnit,
        ManualAmountUnit.milliliter,
      );
      expect(all.last.sourceType, MealSourceType.verifiedCatalog);
      expect(
        (await reloaded.readRecordsForDay('2026-12-22')).single.entryId,
        'manual_1',
      );
      expect((await reloaded.readAll()).single.entryId, 'catalog_1');
      final raw = jsonDecode(slot.raw as String) as Map<String, dynamic>;
      final records = raw['entries'] as List<dynamic>;
      expect(records.first['source_type'], 'user_entered');
      expect(records.last['source_type'], 'verified_catalog');
      await reloaded.delete('catalog_1', confirmed: true);
      expect((await reloaded.readRecords()).single.entryId, 'manual_1');
      await reloaded.delete('manual_1', confirmed: true);
      expect(await reloaded.readRecords(), isEmpty);
    },
  );

  test('missing collections and days return immutable empty lists', () async {
    final all = await repository.readAll();
    final day = await repository.readForDay('2026-12-21');
    expect(all, isEmpty);
    expect(day, isEmpty);
    for (final list in [all, day]) {
      expect(() => list.add(_meal('fixture-1')), throwsUnsupportedError);
    }
    expect(slot.writes, 0);
  });

  test('writes a versioned collection and reopens precise snapshots', () async {
    final entry = _meal('fixture-1');
    await repository.save(entry);
    await repository.save(_meal('fixture-2'));
    expect(jsonDecode(slot.raw! as String), {
      'schema_version': 1,
      'entries': [entry.toJson(), _meal('fixture-2').toJson()],
    });
    final reopened = LocalMealRepository.withStore(slot);
    final entries = await reopened.readAll();
    expect(_ids(entries), ['fixture-1', 'fixture-2']);
    expect(entries.first.toJson(), entry.toJson());
    expect(entries.first.portionG, 150.125);
    expect(entries.first.nutrients.proteinG, 1.23456789);
    expect(entries.first.nutrients.carbsAvailableG, isNull);
    expect(entries.first.nutrients.fatG, 0);
    expect(() => entries.removeLast(), throwsUnsupportedError);
  });

  test('filters by local date and sorts by date, UTC time, then ID', () async {
    for (final entry in [
      _meal('fixture-b'),
      _meal(
        'fixture-other-day',
        day: '2026-12-22',
        recorded: '2026-12-20T08:00:00Z',
      ),
      _meal('fixture-a'),
      _meal('fixture-recent', recorded: '2026-12-22T02:00:00Z'),
    ]) {
      await repository.save(entry);
    }
    expect(_ids(await repository.readAll()), [
      'fixture-other-day',
      'fixture-recent',
      'fixture-a',
      'fixture-b',
    ]);
    final day = await repository.readForDay('2026-12-21');
    expect(_ids(day), ['fixture-recent', 'fixture-a', 'fixture-b']);
    expect(() => day.removeLast(), throwsUnsupportedError);
    expect(await repository.readForDay('2024-02-29'), isEmpty);
    for (final invalid in [
      '2026-02-30',
      '2026-2-01',
      '0000-01-01',
      '2026-12-21T00:00:00Z',
    ]) {
      await expectLater(
        repository.readForDay(invalid),
        _reason(MealStorageError.invalidDay),
      );
    }
  });

  test(
    'serializes overlapping writes, read and delete on the same slot',
    () async {
      final another = LocalMealRepository.withStore(slot);
      final started = slot.writing = Completer<void>();
      final release = slot.releaseWrite = Completer<void>();
      final first = repository.save(_meal('fixture-1'));
      await started.future;
      final second = another.save(_meal('fixture-2'));
      final intermediate = repository.readAll();
      final deletion = another.delete('fixture-1', confirmed: true);
      final last = repository.readAll();
      expect(slot.raw, isNull);
      release.complete();
      await Future.wait([first, second, deletion]);
      expect(_ids(await intermediate), ['fixture-1', 'fixture-2']);
      expect(_ids(await last), ['fixture-2']);
    },
  );

  test('independent slots proceed while another slot is pending', () async {
    final started = slot.writing = Completer<void>();
    final release = slot.releaseWrite = Completer<void>();
    final pending = repository.save(_meal('fixture-1'));
    await started.future;
    final independent = LocalMealRepository.withStore(
      _MemorySlot({}, slot.key),
    );
    try {
      await independent
          .save(_meal('fixture-2'))
          .timeout(const Duration(seconds: 1));
      expect(_ids(await independent.readAll()), ['fixture-2']);
    } finally {
      release.complete();
      await pending;
    }
    expect(_ids(await repository.readAll()), ['fixture-1']);
  });

  test(
    'retry is idempotent and conflicting content preserves the old entry',
    () async {
      final entry = _meal('fixture-1');
      await Future.wait([
        repository.save(entry),
        repository.save(MealEntry.fromJson(entry.toJson())),
      ]);
      expect(slot.writes, 1);
      final before = slot.raw;
      await expectLater(
        repository.save(_meal('fixture-1', energy: 1)),
        _reason(MealStorageError.entryConflict),
      );
      expect(slot.raw, before);
      await repository.save(_meal('fixture-2'));
      expect(_ids(await repository.readAll()), ['fixture-1', 'fixture-2']);
    },
  );

  test('rejects corrupt or unsupported collections without mutation', () async {
    final entry = _meal('fixture-1').toJson();
    final samples = <(Object, MealStorageError)>[
      (false, MealStorageError.corruptCollection),
      ('{"private":"TEST_PRIVATE_PAYLOAD"', MealStorageError.corruptCollection),
      ('null', MealStorageError.corruptCollection),
      (
        '{"schema_version":"1","entries":[]}',
        MealStorageError.corruptCollection,
      ),
      ('{"schema_version":1,"entries":{}}', MealStorageError.corruptCollection),
      ('{"schema_version":2,"entries":[]}', MealStorageError.unsupportedSchema),
      (
        jsonEncode({
          'schema_version': 1,
          'entries': [
            {...entry, 'schema_version': 2},
          ],
        }),
        MealStorageError.unsupportedSchema,
      ),
      (
        jsonEncode({
          'schema_version': 1,
          'entries': [
            {...entry, 'portion_g': -1},
          ],
        }),
        MealStorageError.corruptCollection,
      ),
      (
        jsonEncode({
          'schema_version': 1,
          'entries': [entry, entry],
        }),
        MealStorageError.duplicateEntryId,
      ),
    ];
    for (final (raw, reason) in samples) {
      slot.raw = raw;
      await expectLater(repository.readAll(), _reason(reason));
      await expectLater(repository.readForDay('2026-12-21'), _reason(reason));
      await expectLater(repository.save(_meal('fixture-2')), _reason(reason));
      await expectLater(
        repository.delete('fixture-1', confirmed: true),
        _reason(reason),
      );
      await expectLater(
        repository.clear(confirmed: false),
        _reason(MealStorageError.confirmationRequired),
      );
      expect(slot.raw, raw);
    }
    expect(slot.writes, 0);
    await repository.clear(confirmed: true);
    expect(await repository.readAll(), isEmpty);
  });

  test(
    'sanitizes read and failed write errors and keeps previous data',
    () async {
      await repository.save(_meal('fixture-1'));
      final before = slot.raw;
      slot.failRead = true;
      await expectLater(
        repository.readAll(),
        throwsA(
          isA<MealStorageException>().having(
            (error) => error.toString(),
            'message',
            'MealStorageException(unavailable)',
          ),
        ),
      );
      await expectLater(
        repository.readForDay('2026-12-21'),
        _reason(MealStorageError.unavailable),
      );
      slot.failRead = false;
      slot.failWrite = true;
      await expectLater(
        repository.save(_meal('fixture-2')),
        _reason(MealStorageError.unavailable),
      );
      expect(slot.raw, before);
      expect(_ids(await repository.readAll()), ['fixture-1']);
    },
  );

  test('only confirmed deletion changes a stored entry', () async {
    await repository.save(_meal('fixture-1'));
    await repository.save(_meal('fixture-2'));
    final before = slot.raw;
    await expectLater(
      repository.delete('fixture-1', confirmed: false),
      _reason(MealStorageError.confirmationRequired),
    );
    await repository.delete('not-present', confirmed: true);
    slot.failWrite = true;
    await expectLater(
      repository.delete('fixture-1', confirmed: true),
      _reason(MealStorageError.unavailable),
    );
    expect(slot.raw, before);
    slot.failWrite = false;
    await repository.delete('fixture-1', confirmed: true);
    expect(_ids(await repository.readAll()), ['fixture-2']);
  });

  test(
    'clearing uses separate confirmation and propagates removal failure',
    () async {
      await repository.save(_meal('fixture-1'));
      final before = slot.raw;
      await expectLater(
        repository.clear(confirmed: false),
        _reason(MealStorageError.confirmationRequired),
      );
      slot.failRemove = true;
      await expectLater(
        repository.clear(confirmed: true),
        _reason(MealStorageError.unavailable),
      );
      expect(slot.raw, before);
      slot.failRemove = false;
      await repository.clear(confirmed: true);
      expect(slot.raw, isNull);
      expect(await repository.readAll(), isEmpty);
      await repository.clear(confirmed: true);
    },
  );

  test('meal and profile operations use independent slots', () async {
    final profileSlot = _MemorySlot(slot.values, 'nutriai.user_profile');
    final profiles = LocalUserProfileRepository.withStore(profileSlot);
    await repository.save(_meal('fixture-1'));
    expect(await profiles.read(), isNull);
    final profile = UserProfile(profileId: 'synthetic-profile');
    await profiles.save(profile);
    await profiles.save(profile.copyWith(displayName: 'Sentetik'));
    expect(_ids(await repository.readAll()), ['fixture-1']);
    await profiles.delete();
    expect(_ids(await repository.readAll()), ['fixture-1']);
    await profiles.save(profile);
    final before = profileSlot.raw;
    await repository.delete('fixture-1', confirmed: true);
    await repository.clear(confirmed: true);
    expect(profileSlot.raw, before);
  });

  test(
    'unregistered platform plugin surfaces a controlled availability error',
    () async {
      final local = LocalMealRepository();
      await expectLater(local.readAll(), _reason(MealStorageError.unavailable));
      await expectLater(
        local.save(_meal('fixture-1')),
        _reason(MealStorageError.unavailable),
      );
      await expectLater(
        local.clear(confirmed: true),
        _reason(MealStorageError.unavailable),
      );
    },
  );
}
