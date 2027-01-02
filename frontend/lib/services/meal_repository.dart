import '../models/meal_entry.dart';

abstract interface class MealRepository {
  /// Returns an immutable list, newest consumption day first.
  Future<List<MealEntry>> readAll();

  /// Filters by the recorded local calendar date (YYYY-MM-DD).
  Future<List<MealEntry>> readForDay(String consumedOnLocal);

  /// Repeating an identical entry is a no-op. Its ID cannot be reused for
  /// different contents.
  Future<void> save(MealEntry entry);

  /// Only a confirmed request may delete an entry. A missing ID is a no-op.
  Future<void> delete(String entryId, {required bool confirmed});

  /// With explicit confirmation, removes the entire collection, including
  /// unreadable data.
  Future<void> clear({required bool confirmed});
}

/// Provides access to all record types in the existing history store.
abstract interface class MixedMealRepository implements MealRepository {
  Future<List<MealRecord>> readRecords();
  Future<List<MealRecord>> readRecordsForDay(String consumedOnLocal);
  Future<void> saveRecord(MealRecord entry);
}

extension MealRepositoryRecords on MealRepository {
  Future<List<MealRecord>> allMealRecords() {
    final repository = this;
    return repository is MixedMealRepository
        ? repository.readRecords()
        : repository.readAll();
  }

  Future<List<MealRecord>> mealRecordsForDay(String day) {
    final repository = this;
    return repository is MixedMealRepository
        ? repository.readRecordsForDay(day)
        : repository.readForDay(day);
  }
}

enum MealStorageError {
  corruptCollection,
  unsupportedSchema,
  duplicateEntryId,
  entryConflict,
  invalidDay,
  confirmationRequired,
  unavailable,
}

final class MealStorageException implements Exception {
  const MealStorageException(this.reason);

  final MealStorageError reason;

  @override
  String toString() => 'MealStorageException(${reason.name})';
}
