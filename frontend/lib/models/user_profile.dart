import 'daily_nutrition_goals.dart';

/// A local user profile, independent of the food catalog.
final class UserProfile {
  static const int currentSchemaVersion = 2;

  static bool supportsSchemaVersion(int version) =>
      version == 1 || version == currentSchemaVersion;

  /// Limits UI space and stored text while allowing Unicode and emoji.
  /// The limit counts Unicode code points, including combining marks.
  static const int maxDisplayNameLength = 50;

  static const Object _unchanged = Object();
  static final RegExp _profileIdPattern = RegExp(
    r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$',
  );

  factory UserProfile({
    required String profileId,
    String? displayName,
    DailyNutritionGoals dailyGoals = DailyNutritionGoals.empty,
  }) {
    if (_profileIdPattern.matchAsPrefix(profileId)?.end != profileId.length) {
      throw const FormatException('Geçersiz profile_id.');
    }
    return UserProfile._(
      profileId,
      _normalizeDisplayName(displayName),
      dailyGoals,
    );
  }

  factory UserProfile.fromJson(Object? value) {
    if (value is! Map<String, Object?>) {
      throw const FormatException('Profil bir JSON nesnesi olmalı.');
    }

    final version = value['schema_version'];
    if (version is! int) {
      throw const FormatException('schema_version bir tam sayı olmalı.');
    }
    if (!supportsSchemaVersion(version)) {
      throw const FormatException('Desteklenmeyen profil şema sürümü.');
    }

    final profileId = value['profile_id'];
    if (profileId is! String) {
      throw const FormatException('profile_id bir metin olmalı.');
    }
    return UserProfile(
      profileId: profileId,
      displayName: _normalizeDisplayName(value['display_name']),
      dailyGoals: version == 1
          ? DailyNutritionGoals.empty
          : DailyNutritionGoals.fromJson(value['daily_goals']),
    );
  }

  const UserProfile._(this.profileId, this.displayName, this.dailyGoals);

  final String profileId;
  final String? displayName;
  final DailyNutritionGoals dailyGoals;
  int get schemaVersion => currentSchemaVersion;

  Map<String, Object?> toJson() => {
    'profile_id': profileId,
    'schema_version': schemaVersion,
    'display_name': displayName,
    'daily_goals': dailyGoals.toJson(),
  };

  /// Omitting the name keeps its value. Passing null clears it.
  UserProfile copyWith({
    Object? displayName = _unchanged,
    DailyNutritionGoals? dailyGoals,
  }) => UserProfile._(
    profileId,
    identical(displayName, _unchanged)
        ? this.displayName
        : _normalizeDisplayName(displayName),
    dailyGoals ?? this.dailyGoals,
  );

  static String? _normalizeDisplayName(Object? value) {
    if (value == null) return null;
    if (value is! String) {
      throw const FormatException('display_name bir metin veya null olmalı.');
    }
    final name = value.trim();
    if (name.isEmpty) return null;
    if (name.runes.length > maxDisplayNameLength) {
      throw const FormatException('display_name en fazla 50 karakter olmalı.');
    }
    return name;
  }
}
