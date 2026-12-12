import 'dart:async';
import 'dart:convert';

import 'package:http/http.dart' as http;

import '../models/nutrition_models.dart';

enum NutritionApiFailure {
  httpRejected,
  unexpectedStatus,
  timeout,
  connection,
  invalidUtf8,
  invalidJson,
  invalidShape,
  invalidModel,
  mismatchedCalculation,
}

final class NutritionApiException implements Exception {
  const NutritionApiException._(
    this.failure,
    this.message, {
    this.statusCode,
    this.apiError,
  });

  final NutritionApiFailure failure;

  /// Güvenli kullanıcı mesajı. Sunucu gövdesi veya istisna ayrıntısı içermez.
  final String message;

  final int? statusCode;

  /// Alan bazlı doğrulama ve servis kodları için sunucu metaverisi.
  /// Kullanıcı arayüzünde doğrudan gösterilmemelidir.
  final NutritionApiError? apiError;

  @override
  String toString() => message;
}

/// Enjekte edilen istemciye sahiplik etmeden yerel besin rotalarını çağırır.
final class NutritionApi {
  factory NutritionApi({
    required http.Client client,
    Uri? baseUrl,
    Duration timeout = const Duration(seconds: 20),
  }) {
    final root = baseUrl ?? Uri.parse('http://127.0.0.1:8000');
    if ((root.scheme != 'http' && root.scheme != 'https') ||
        root.host.isEmpty ||
        root.userInfo.isNotEmpty ||
        root.hasQuery ||
        root.hasFragment ||
        root.pathSegments.any((segment) => segment.isNotEmpty)) {
      throw ArgumentError('baseUrl geçerli bir HTTP(S) kök adresi olmalı.');
    }
    if (timeout <= Duration.zero) {
      throw ArgumentError('timeout sıfırdan büyük olmalı.');
    }
    return NutritionApi._(client, root, timeout);
  }

  NutritionApi._(this._client, this._baseUrl, this.timeout);

  final http.Client _client;
  final Uri _baseUrl;
  final Duration timeout;

  Future<NutritionCatalog> fetchCatalog() =>
      _request('GET', '/api/food/catalog', NutritionCatalog.fromJson);

  Future<NutritionCalculationResult> calculateNutrition(
    NutritionCalculationRequest request,
  ) async {
    final result = await _request(
      'POST',
      '/api/food/nutrition/calculate',
      NutritionCalculationResult.fromJson,
      body: request.toJson(),
    );
    if (result.profileId != request.profileId ||
        result.portionG != request.portionG) {
      throw const NutritionApiException._(
        NutritionApiFailure.mismatchedCalculation,
        'Hesaplama yanıtı seçilen profil veya gramajla eşleşmiyor.',
        statusCode: 200,
      );
    }
    return result;
  }

  Future<T> _request<T>(
    String method,
    String path,
    T Function(Object?) parse, {
    Map<String, Object>? body,
  }) async {
    final request = http.Request(method, _baseUrl.replace(path: path))
      ..followRedirects = false
      ..headers['Accept'] = 'application/json';
    if (body != null) {
      request.headers['Content-Type'] = 'application/json';
      request.bodyBytes = utf8.encode(jsonEncode(body));
    }

    final http.Response response;
    try {
      response = await _client
          .send(request)
          .then(http.Response.fromStream)
          .timeout(timeout);
    } on TimeoutException {
      throw const NutritionApiException._(
        NutritionApiFailure.timeout,
        'Besin sunucusu zamanında yanıt vermedi.',
      );
    } on http.ClientException {
      throw const NutritionApiException._(
        NutritionApiFailure.connection,
        'Besin sunucusuna bağlanılamadı.',
      );
    }

    if (response.statusCode != 200) throw _httpFailure(response);

    final String text;
    try {
      text = utf8.decode(response.bodyBytes);
    } on FormatException {
      throw _invalidResponse(NutritionApiFailure.invalidUtf8);
    }

    final Object? decoded;
    try {
      decoded = jsonDecode(text);
    } on FormatException {
      throw _invalidResponse(NutritionApiFailure.invalidJson);
    }
    if (decoded is! Map<String, Object?>) {
      throw _invalidResponse(NutritionApiFailure.invalidShape);
    }
    try {
      return parse(decoded);
    } on FormatException {
      throw _invalidResponse(NutritionApiFailure.invalidModel);
    }
  }

  static NutritionApiException _invalidResponse(NutritionApiFailure failure) =>
      NutritionApiException._(
        failure,
        'Sunucudan geçersiz besin verisi alındı.',
        statusCode: 200,
      );

  static NutritionApiException _httpFailure(http.Response response) {
    final status = response.statusCode;
    final message = switch (status) {
      400 => 'Gönderilen besin isteği okunamadı.',
      404 => 'Seçilen yemek veya besin profili bulunamadı. Kataloğu yenileyin.',
      422 => 'Besin profili, gramaj veya onay bilgilerini kontrol edin.',
      500 => 'Besin kataloğuna şu anda erişilemiyor.',
      _ => null,
    };

    NutritionApiError? apiError;
    try {
      apiError = NutritionApiError.fromJson(
        jsonDecode(utf8.decode(response.bodyBytes)),
        statusCode: status,
      );
    } on FormatException {
      // Gövde geçersiz olsa da HTTP durumu hata nesnesinde korunur.
    }
    return NutritionApiException._(
      message == null
          ? NutritionApiFailure.unexpectedStatus
          : NutritionApiFailure.httpRejected,
      message ?? 'Besin sunucusu beklenmeyen bir yanıt döndürdü.',
      statusCode: status,
      apiError: apiError,
    );
  }
}
