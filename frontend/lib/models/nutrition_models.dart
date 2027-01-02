/// NutriAI'nin yerel besin API'si için salt okunur veri modelleri.
final class NutritionCatalog {
  factory NutritionCatalog.fromJson(Object? value) {
    final json = _Json(value, 'catalog');
    final schema = json.oneOf<String>('schema_version', const ['1.0.0']);
    final basis = json.oneOf<int>('reference_basis_g', const [100]);
    final definitions = _Json(
      json.required<Object>('nutrient_definitions'),
      'nutrient_definitions',
    );
    final foods = List<CatalogFood>.unmodifiable(
      json.required<List<Object?>>('foods').map(CatalogFood.fromJson),
    );
    final foodIds = <String>{};
    final modelClasses = <String>{};
    final profileIds = <String>{};
    for (final food in foods) {
      if (!foodIds.add(food.foodId)) {
        json.reject('foods', 'tekrarlanan yemek kimliği');
      }
      if (food.modelClass case final String modelClass) {
        if (!modelClasses.add(modelClass)) {
          json.reject('foods', 'tekrarlanan model sınıfı');
        }
      }
      for (final profile in food.profiles) {
        if (!profileIds.add(profile.profileId)) {
          json.reject('foods', 'tekrarlanan profil kimliği');
        }
      }
    }
    return NutritionCatalog._(
      schema,
      json.text('catalog_version'),
      basis,
      Map<String, NutrientDefinition>.unmodifiable(
        definitions.fields.map(
          (key, value) => MapEntry(key, NutrientDefinition.fromJson(value)),
        ),
      ),
      foods,
    );
  }

  const NutritionCatalog._(
    this.schemaVersion,
    this.catalogVersion,
    this.referenceBasisG,
    this.nutrientDefinitions,
    this.foods,
  );

  final String schemaVersion;
  final String catalogVersion;
  final int referenceBasisG;
  final Map<String, NutrientDefinition> nutrientDefinitions;
  final List<CatalogFood> foods;
}

final class NutrientDefinition {
  factory NutrientDefinition.fromJson(Object? value) =>
      NutrientDefinition._(_Json(value, 'nutrient_definition'));

  NutrientDefinition._(_Json json)
    : unit = json.oneOf<String>('unit', const ['kcal', 'g']),
      nameTr = json.text('name_tr'),
      sourceName = json.optional<String>('source_name'),
      definitionTr = json.optional<String>('definition_tr'),
      fdcNutrientId = json.optional<int>('fdc_nutrient_id');

  final String unit;
  final String nameTr;
  final String? sourceName;
  final String? definitionTr;
  final int? fdcNutrientId;
}

final class CatalogFood {
  factory CatalogFood.fromJson(Object? value) =>
      CatalogFood._(_Json(value, 'food'));

  CatalogFood._(_Json json)
    : foodId = json.identifier('food_id'),
      modelClass = json.field('model_class') == null
          ? null
          : json.identifier('model_class'),
      nameTr = json.text('name_tr'),
      nameEn = json.text('name_en'),
      aliases = List<String>.unmodifiable(
        json.required<List<Object?>>('aliases').map((alias) {
          if (alias is! String) json.reject('aliases', 'takma ad metin olmalı');
          return alias;
        }),
      ),
      nutritionAvailable = json.required<bool>('nutrition_available'),
      profiles = List<NutritionProfile>.unmodifiable(
        json.required<List<Object?>>('profiles').map(NutritionProfile.fromJson),
      ) {
    if (nutritionAvailable != profiles.isNotEmpty) {
      json.reject('nutrition_available', 'profil listesiyle uyuşmuyor');
    }
  }

  final String foodId;
  final String? modelClass;
  final String nameTr;
  final String nameEn;
  final List<String> aliases;
  final bool nutritionAvailable;
  final List<NutritionProfile> profiles;
}

abstract class _ProfileDetails {
  _ProfileDetails(_Json json)
    : profileId = json.identifier('profile_id'),
      preparation = json.text('preparation'),
      limitations = json.text('limitations'),
      edibleBasis = json.oneOf<String>('edible_basis', const [
        'ready_to_eat_edible_portion',
      ]),
      sourceVerification = json.oneOf<String>('source_verification', const [
        'verified',
      ]),
      matchScope = json.oneOf<String>('match_scope', const [
        'general_reference',
        'specific_variant',
      ]),
      requiresUserConfirmation = json.oneOf<bool>(
        'requires_user_confirmation',
        const [true],
      ),
      source = NutritionSource.fromJson(json.required<Object>('source'));

  final String profileId;
  final String preparation;
  final String limitations;
  final String edibleBasis;
  final String sourceVerification;
  final String matchScope;
  final bool requiresUserConfirmation;
  final NutritionSource source;
}

final class NutritionProfile extends _ProfileDetails {
  factory NutritionProfile.fromJson(Object? value) =>
      NutritionProfile._(_Json(value, 'profile'));

  NutritionProfile._(super.json)
    : nameTr = json.text('name_tr'),
      nameEn = json.text('name_en'),
      basisG = json.oneOf<int>('basis_g', const [100]),
      nutrients = NutritionValues.fromJson(json.required<Object>('nutrients'));

  final String nameTr;
  final String nameEn;
  final int basisG;
  final NutritionValues nutrients;
}

abstract interface class NutrientValues {
  double? get energyKcal;
  double? get proteinG;
  double? get carbsTotalG;
  double? get carbsAvailableG;
  double? get fatG;
  double? get fiberG;
}

final class NutritionValues implements NutrientValues {
  factory NutritionValues.fromJson(Object? value) =>
      NutritionValues._(_Json(value, 'nutrients'));

  NutritionValues._(_Json json)
    : energyKcal = json.number('energy_kcal'),
      proteinG = json.number('protein_g'),
      carbsTotalG = json.number('carbs_total_g'),
      carbsAvailableG = json.field('carbs_available_g') == null
          ? null
          : json.number('carbs_available_g'),
      fatG = json.number('fat_g'),
      fiberG = json.number('fiber_g');

  @override
  final double energyKcal;
  @override
  final double proteinG;
  @override
  final double carbsTotalG;
  @override
  final double? carbsAvailableG;
  @override
  final double fatG;
  @override
  final double fiberG;
}

final class NutritionSource {
  factory NutritionSource.fromJson(Object? value) =>
      NutritionSource._(_Json(value, 'source'));

  NutritionSource._(_Json json)
    : sourceId = json.identifier('source_id'),
      sourceRecordId = json.text('source_record_id'),
      originalFoodDescription = json.text('original_food_description'),
      sourceRelease = json.text('source_release'),
      sourceUrl = json.text('source_url'),
      license = json.text('license'),
      attribution = json.text('attribution'),
      method = json.text('method'),
      fnddsFoodCode = json.optional<String>('fndds_food_code'),
      fdcId = json.optional<int>('fdc_id', checkPresence: true);

  final String sourceId;
  final String sourceRecordId;
  final String originalFoodDescription;
  final String sourceRelease;
  final String sourceUrl;
  final String license;
  final String attribution;
  final String method;
  final String? fnddsFoodCode;
  final int? fdcId;
}

final class NutritionCalculationRequest {
  NutritionCalculationRequest({
    required this.profileId,
    required this.portionG,
    required this.confirmed,
  }) {
    if (profileId.trim().isEmpty) {
      throw ArgumentError('profileId boş olamaz.');
    }
    if (!_validPortion(portionG)) {
      throw ArgumentError('portionG sonlu ve 0,01–10.000 g arasında olmalı.');
    }
    if (!confirmed) {
      throw ArgumentError('confirmed için açık kullanıcı onayı gerekli.');
    }
  }

  final String profileId;
  final num portionG;
  final bool confirmed;

  Map<String, Object> toJson() => {
    'profile_id': profileId,
    'portion_g': portionG,
    'confirmed': confirmed,
  };
}

final class NutritionCalculationResult extends _ProfileDetails {
  factory NutritionCalculationResult.fromJson(Object? value) =>
      NutritionCalculationResult._(_Json(value, 'calculation'));

  NutritionCalculationResult._(_Json json)
    : foodId = json.identifier('food_id'),
      foodNameTr = json.text('food_name_tr'),
      foodNameEn = json.text('food_name_en'),
      profileNameTr = json.text('profile_name_tr'),
      profileNameEn = json.text('profile_name_en'),
      portionG = json.number('portion_g'),
      referenceBasisG = json.oneOf<int>('reference_basis_g', const [100]),
      catalogVersion = json.text('catalog_version'),
      nutrients = NutritionValues.fromJson(json.required<Object>('nutrients')),
      referenceNutrients = NutritionValues.fromJson(
        json.required<Object>('reference_nutrients'),
      ),
      estimateNote = json.fields.containsKey('estimate_note')
          ? json.required<String>('estimate_note')
          : _defaultEstimateNote,
      super(json) {
    if (!_validPortion(portionG)) {
      json.reject('portion_g', '0,01–10.000 g arasında olmalı');
    }
  }

  static const _defaultEstimateNote =
      'Değerler kaynak profilinden hesaplanan tahminlerdir. '
      'Gramaj kullanıcı girdisidir ve fotoğraftan ölçülmez.';

  final String foodId;
  final String foodNameTr;
  final String foodNameEn;
  final String profileNameTr;
  final String profileNameEn;
  final double portionG;
  final int referenceBasisG;
  final String catalogVersion;
  final NutritionValues nutrients;
  final NutritionValues referenceNutrients;
  final String estimateNote;
}

final class NutritionApiError {
  factory NutritionApiError.fromJson(Object? value, {required int statusCode}) {
    final json = _Json(value, 'error');
    final detail = switch (json.field('detail')) {
      final String text => NutritionTextErrorDetail._(text),
      final Map<String, Object?> service => NutritionServiceErrorDetail._(
        _Json(service, 'detail'),
      ),
      final List<Object?> issues => NutritionValidationErrorDetail._(
        List<NutritionValidationIssue>.unmodifiable(
          issues.map(
            (issue) => NutritionValidationIssue._(_Json(issue, 'detail[]')),
          ),
        ),
      ),
      _ => json.reject(
        'detail',
        'metin, servis hatası veya doğrulama listesi olmalı',
      ),
    };
    return NutritionApiError._(statusCode, detail);
  }

  const NutritionApiError._(this.statusCode, this.detail);

  final int statusCode;
  final NutritionErrorDetail detail;
}

sealed class NutritionErrorDetail {
  const NutritionErrorDetail();
}

final class NutritionTextErrorDetail extends NutritionErrorDetail {
  const NutritionTextErrorDetail._(this.text);

  final String text;
}

final class NutritionServiceErrorDetail extends NutritionErrorDetail {
  NutritionServiceErrorDetail._(_Json json)
    : code = json.text('code'),
      message = json.required<String>('message');

  final String code;
  final String message;
}

final class NutritionValidationErrorDetail extends NutritionErrorDetail {
  const NutritionValidationErrorDetail._(this.issues);

  final List<NutritionValidationIssue> issues;
}

final class NutritionValidationIssue {
  NutritionValidationIssue._(_Json json)
    : loc = List<Object>.unmodifiable(
        json.required<List<Object?>>('loc').map((part) {
          if (part is String) return part;
          if (part is int) return part;
          json.reject('loc', 'öğeler metin veya tamsayı olmalı');
        }),
      ),
      msg = json.required<String>('msg'),
      type = json.text('type');

  /// Backend konumundaki metin anahtarları ve tamsayı indisleri.
  final List<Object> loc;
  final String msg;
  final String type;
}

bool _validPortion(num value) =>
    value.isFinite && value >= 0.01 && value <= 10000;

class _Json {
  factory _Json(Object? value, String context) {
    if (value is! Map<String, Object?>) {
      throw FormatException('$context: JSON nesnesi bekleniyor.');
    }
    return _Json._(value, context);
  }

  const _Json._(this.fields, this.context);

  final Map<String, Object?> fields;
  final String context;

  Never reject(String key, String reason) =>
      throw FormatException('$context.$key: $reason.');

  Object? field(String key) {
    if (!fields.containsKey(key)) reject(key, 'zorunlu alan eksik');
    return fields[key];
  }

  T required<T>(String key) {
    final value = field(key);
    if (value is! T) reject(key, '$T bekleniyor');
    return value;
  }

  T? optional<T extends Object>(String key, {bool checkPresence = false}) {
    final value = checkPresence ? field(key) : fields[key];
    if (value == null) return null;
    if (value is! T) reject(key, '$T veya null bekleniyor');
    return value;
  }

  String text(String key) {
    final value = required<String>(key);
    if (value.trim().isEmpty) reject(key, 'boş metin kabul edilmez');
    return value;
  }

  String identifier(String key) {
    final value = required<String>(key);
    if (RegExp(r'^[a-z0-9]+(?:_[a-z0-9]+)*').stringMatch(value) != value ||
        value.isEmpty) {
      reject(key, 'geçersiz kimlik');
    }
    return value;
  }

  T oneOf<T>(String key, List<T> allowed) {
    final value = required<T>(key);
    if (!allowed.contains(value)) reject(key, 'beklenen değerler: $allowed');
    return value;
  }

  double number(String key) {
    final value = required<num>(key).toDouble();
    if (!value.isFinite || value < 0) {
      reject(key, 'sonlu ve negatif olmayan sayı bekleniyor');
    }
    return value;
  }
}
