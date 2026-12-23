import 'package:flutter/material.dart';

import '../app/nutrition_display.dart';
import '../app/theme.dart';

class NutriSectionHeading extends StatelessWidget {
  const NutriSectionHeading(this.title, {super.key, this.description});

  final String title;
  final String? description;

  @override
  Widget build(BuildContext context) {
    final typography = Theme.of(context).textTheme;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Semantics(
          header: true,
          child: Text(title, style: typography.titleMedium),
        ),
        if (description case final text?) ...[
          const SizedBox(height: NutriSpacing.xs),
          Text(text, style: typography.bodySmall),
        ],
      ],
    );
  }
}

enum NutriStatus { loading, empty, error }

class NutriStatusMessage extends StatelessWidget {
  const NutriStatusMessage({
    super.key,
    required this.status,
    required this.message,
  });

  final NutriStatus status;
  final String message;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final (icon, color) = switch (status) {
      NutriStatus.loading => (
        Icons.hourglass_top_rounded,
        theme.colorScheme.primary,
      ),
      NutriStatus.empty => (
        Icons.inbox_outlined,
        theme.colorScheme.onSurfaceVariant,
      ),
      NutriStatus.error => (
        Icons.error_outline_rounded,
        theme.colorScheme.error,
      ),
    };
    return Semantics(
      liveRegion: true,
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(icon, size: 20, color: color),
          const SizedBox(width: NutriSpacing.sm),
          Expanded(
            child: Text(
              message,
              style: theme.textTheme.bodyMedium?.copyWith(color: color),
            ),
          ),
        ],
      ),
    );
  }
}

class NutrientValueLine extends StatelessWidget {
  const NutrientValueLine({
    super.key,
    required this.label,
    required this.value,
    required this.unit,
    this.isPartial = false,
    this.emphasized = false,
  });

  final String label;
  final double? value;
  final String unit;
  final bool isPartial;
  final bool emphasized;

  @override
  Widget build(BuildContext context) {
    final typography = Theme.of(context).textTheme;
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: NutriSpacing.xs),
      child: Text.rich(
        TextSpan(
          text: '$label: ',
          children: [
            TextSpan(
              text: formatNutrient(value, unit),
              style: emphasized
                  ? typography.displaySmall
                  : typography.titleSmall,
            ),
            if (isPartial)
              TextSpan(text: ' · Kısmi toplam', style: typography.bodySmall),
          ],
        ),
        style: typography.bodyMedium,
      ),
    );
  }
}
