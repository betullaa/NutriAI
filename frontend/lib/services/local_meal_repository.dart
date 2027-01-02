import 'dart:convert';

import 'package:shared_preferences/shared_preferences.dart';

import '../models/meal_entry.dart';
import 'meal_repository.dart';

/// One storage slot. Reuse its instance for repositories sharing that slot.
abstract interface class MealRecordStore {
  Future<Object?> read();
  Future<void> write(String json);
  Future<void> remove();
}

/// Serializes operations within one Dart isolate. The preferences API does
/// not guarantee physical disk persistence or coordination across tabs.
final class LocalMealRepository implements MixedMealRepository {
  LocalMealRepository() : this.withStore(_preferencesStore);

  LocalMealRepository.withStore(this._store)
    : _queue = _queues[_store] ??= _MealOperationQueue();

  static const int currentStorageSchemaVersion = 1;
  static final _preferencesStore = _PreferencesMealStore();
  static final _queues = Expando<_MealOperationQueue>();

  final MealRecordStore _store;
  final _MealOperationQueue _queue;

  @override
  Future<List<MealEntry>> readAll() => _queue.run(
    () async =>
        List.unmodifiable((await _readEntries()).whereType<MealEntry>()),
  );

  @override
  Future<List<MealRecord>> readRecords() => _queue.run(_readEntries);

  @override
  Future<List<MealRecord>> readRecordsForDay(String consumedOnLocal) =>
      _queue.run(() async {
        if (!MealEntry.isValidConsumedOnLocal(consumedOnLocal)) {
          throw const MealStorageException(MealStorageError.invalidDay);
        }
        return List.unmodifiable(
          (await _readEntries()).where(
            (entry) => entry.consumedOnLocal == consumedOnLocal,
          ),
        );
      });

  @override
  Future<List<MealEntry>> readForDay(String consumedOnLocal) =>
      _queue.run(() async {
        if (!MealEntry.isValidConsumedOnLocal(consumedOnLocal)) {
          throw const MealStorageException(MealStorageError.invalidDay);
        }
        final entries = await _readEntries();
        return List.unmodifiable(
          entries.whereType<MealEntry>().where(
            (entry) => entry.consumedOnLocal == consumedOnLocal,
          ),
        );
      });

  @override
  Future<void> save(MealEntry entry) => saveRecord(entry);

  @override
  Future<void> saveRecord(MealRecord entry) => _queue.run(() async {
    if (entry is! MealEntry && entry is! ManualMealEntry) {
      throw const MealStorageException(MealStorageError.corruptCollection);
    }
    final entries = await _readEntries();
    for (final existing in entries) {
      if (existing.entryId != entry.entryId) continue;
      if (jsonEncode(existing.toJson()) == jsonEncode(entry.toJson())) return;
      throw const MealStorageException(MealStorageError.entryConflict);
    }
    await _writeEntries([...entries, entry]..sort(_compareEntries));
  });

  @override
  Future<void> delete(String entryId, {required bool confirmed}) =>
      _queue.run(() async {
        _requireConfirmation(confirmed);
        final entries = await _readEntries();
        final remaining = entries
            .where((entry) => entry.entryId != entryId)
            .toList();
        if (remaining.length == entries.length) return;
        await _writeEntries(remaining);
      });

  @override
  Future<void> clear({required bool confirmed}) => _queue.run(() async {
    _requireConfirmation(confirmed);
    await _accessStore(_store.remove);
  });

  Future<List<MealRecord>> _readEntries() async {
    final raw = await _accessStore(_store.read);
    if (raw == null) return const [];
    if (raw is! String) _corrupt();

    try {
      final decoded = jsonDecode(raw);
      if (decoded is! Map<String, Object?>) _corrupt();
      final version = decoded['schema_version'];
      if (version is! int) _corrupt();
      if (version != currentStorageSchemaVersion) _unsupported();
      final records = decoded['entries'];
      if (records is! List<Object?>) _corrupt();

      final entries = <MealRecord>[];
      final ids = <String>{};
      for (final record in records) {
        final entryVersion = record is Map<String, Object?>
            ? record['schema_version']
            : null;
        if (entryVersion is int &&
            entryVersion != MealEntry.currentSchemaVersion &&
            entryVersion != 2) {
          _unsupported();
        }
        if (entryVersion == 2 &&
            record is Map<String, Object?> &&
            record['source_type'] != 'user_entered') {
          _unsupported();
        }
        final MealRecord entry = entryVersion == 2
            ? ManualMealEntry.fromJson(record)
            : MealEntry.fromJson(record);
        if (!ids.add(entry.entryId)) {
          throw const MealStorageException(MealStorageError.duplicateEntryId);
        }
        entries.add(entry);
      }
      return List.unmodifiable(entries..sort(_compareEntries));
    } on FormatException {
      // A JSON parser error may contain parts of the stored payload.
      _corrupt();
    }
  }

  // Callers pass validated MealEntry instances and preserve unique IDs.
  Future<void> _writeEntries(List<MealRecord> entries) => _accessStore(
    () => _store.write(
      jsonEncode({
        'schema_version': currentStorageSchemaVersion,
        'entries': [for (final entry in entries) entry.toJson()],
      }),
    ),
  );

  static int _compareEntries(MealRecord first, MealRecord second) {
    final day = second.consumedOnLocal.compareTo(first.consumedOnLocal);
    if (day != 0) return day;
    final time = second.recordedAtUtc.compareTo(first.recordedAtUtc);
    if (time != 0) return time;
    return first.entryId.compareTo(second.entryId);
  }

  static void _requireConfirmation(bool confirmed) {
    if (!confirmed) {
      throw const MealStorageException(MealStorageError.confirmationRequired);
    }
  }

  static Never _unsupported() =>
      throw const MealStorageException(MealStorageError.unsupportedSchema);

  static Never _corrupt() =>
      throw const MealStorageException(MealStorageError.corruptCollection);

  static Future<T> _accessStore<T>(Future<T> Function() operation) async {
    try {
      return await operation();
    } catch (_) {
      throw const MealStorageException(MealStorageError.unavailable);
    }
  }
}

final class _MealOperationQueue {
  Future<void>? _pending;

  Future<T> run<T>(Future<T> Function() operation) {
    final previous = _pending;
    final result = previous == null
        ? Future<T>.microtask(operation)
        : previous.then((_) => operation());
    final completed = result.then<void>(
      (_) {},
      onError: (Object _, StackTrace _) {},
    );
    _pending = completed;
    completed.then((_) {
      if (identical(_pending, completed)) _pending = null;
    });
    return result;
  }
}

final class _PreferencesMealStore implements MealRecordStore {
  static const _key = 'nutriai.meal_history';
  late final _preferences = SharedPreferencesAsync();

  @override
  Future<Object?> read() async {
    final values = await _preferences.getAll(allowList: {_key});
    return values[_key];
  }

  @override
  Future<void> write(String json) => _preferences.setString(_key, json);

  @override
  Future<void> remove() => _preferences.remove(_key);
}
