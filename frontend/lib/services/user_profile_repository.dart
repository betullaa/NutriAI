import '../models/user_profile.dart';

abstract interface class UserProfileRepository {
  /// Returns null when no profile is stored.
  Future<UserProfile?> read();

  /// Rejects unreadable records and changes to an existing profile's identity.
  Future<void> save(UserProfile profile);

  /// Confirmation must come from the user when deleting an unreadable record.
  Future<void> delete({bool confirmUnreadable = false});
}

enum UserProfileStorageError {
  corruptRecord,
  unsupportedSchema,
  differentProfileId,
  unavailable,
}

final class UserProfileStorageException implements Exception {
  const UserProfileStorageException(this.reason);

  final UserProfileStorageError reason;

  @override
  String toString() => 'UserProfileStorageException(${reason.name})';
}
