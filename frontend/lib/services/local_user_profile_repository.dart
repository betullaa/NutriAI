import 'dart:convert';

import 'package:shared_preferences/shared_preferences.dart';

import '../models/user_profile.dart';
import 'user_profile_repository.dart';

/// Storage boundary for one profile record.
abstract interface class UserProfileRecordStore {
  Future<Object?> read();
  Future<void> write(String json);
  Future<void> remove();
}

final class LocalUserProfileRepository implements UserProfileRepository {
  LocalUserProfileRepository() : this.withStore(_preferencesStore);

  LocalUserProfileRepository.withStore(this._store)
    : _queue = _queues[_store] ??= _ProfileOperationQueue();

  static final _preferencesStore = _PreferencesProfileStore();
  static final _queues = Expando<_ProfileOperationQueue>();
  final UserProfileRecordStore _store;
  final _ProfileOperationQueue _queue;

  @override
  Future<UserProfile?> read() => _queue.run(_readProfile);

  @override
  Future<void> save(UserProfile profile) => _queue.run(() async {
    final existing = await _readProfile();
    if (existing != null && existing.profileId != profile.profileId) {
      throw const UserProfileStorageException(
        UserProfileStorageError.differentProfileId,
      );
    }
    await _accessStore(() => _store.write(jsonEncode(profile.toJson())));
  });

  @override
  Future<void> delete({bool confirmUnreadable = false}) => _queue.run(() async {
    try {
      if (await _readProfile() == null) return;
    } on UserProfileStorageException catch (error) {
      if (!confirmUnreadable ||
          error.reason == UserProfileStorageError.unavailable) {
        rethrow;
      }
    }
    await _accessStore(_store.remove);
  });

  Future<UserProfile?> _readProfile() async {
    final raw = await _accessStore(_store.read);
    if (raw == null) return null;
    if (raw is! String) {
      throw const UserProfileStorageException(
        UserProfileStorageError.corruptRecord,
      );
    }

    try {
      final decoded = jsonDecode(raw);
      if (decoded is Map<String, Object?>) {
        final version = decoded['schema_version'];
        if (version is int && !UserProfile.supportsSchemaVersion(version)) {
          throw const UserProfileStorageException(
            UserProfileStorageError.unsupportedSchema,
          );
        }
      }
      return UserProfile.fromJson(decoded);
    } on FormatException {
      // Parser errors can include parts of the raw record.
      throw const UserProfileStorageException(
        UserProfileStorageError.corruptRecord,
      );
    }
  }

  static Future<T> _accessStore<T>(Future<T> Function() operation) async {
    try {
      return await operation();
    } catch (_) {
      throw const UserProfileStorageException(
        UserProfileStorageError.unavailable,
      );
    }
  }
}

/// Repositories sharing a physical record store also share its operation queue.
final class _ProfileOperationQueue {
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

final class _PreferencesProfileStore implements UserProfileRecordStore {
  static const _key = 'nutriai.user_profile';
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
