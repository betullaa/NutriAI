import 'package:flutter/material.dart';

import '../app/theme.dart';

class HomeOverview extends StatelessWidget {
  const HomeOverview({
    super.key,
    required this.displayName,
    required this.intakeCard,
    required this.goalsCard,
    required this.onAnalyze,
    required this.onChat,
    required this.onProfile,
  });

  static const maxContentWidth = 768.0;

  final String? displayName;
  final Widget intakeCard;
  final Widget? goalsCard;
  final VoidCallback onAnalyze;
  final VoidCallback onChat;
  final VoidCallback onProfile;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final name = displayName;
    final goals = goalsCard;
    final textScale = MediaQuery.textScalerOf(context).scale(16) / 16;

    return SingleChildScrollView(
      padding: const EdgeInsets.fromLTRB(
        NutriSpacing.md,
        NutriSpacing.md,
        NutriSpacing.md,
        NutriSpacing.lg,
      ),
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: maxContentWidth),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Row(
                children: [
                  ExcludeSemantics(
                    child: SizedBox.square(
                      dimension: 48,
                      child: DecoratedBox(
                        decoration: BoxDecoration(
                          color: theme.colorScheme.primary,
                          borderRadius: NutriRadius.lgAll,
                        ),
                        child: Icon(
                          Icons.restaurant_rounded,
                          color: theme.colorScheme.onPrimary,
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: NutriSpacing.sm),
                  Expanded(
                    child: Text(
                      'NutriAI',
                      style: theme.textTheme.headlineLarge,
                    ),
                  ),
                  IconButton(
                    tooltip: 'Profil',
                    onPressed: onProfile,
                    icon: const Icon(Icons.account_circle_outlined),
                  ),
                ],
              ),
              const SizedBox(height: NutriSpacing.md),
              Semantics(
                header: true,
                child: Text(
                  name == null ? 'MERHABA! 👋' : 'Merhaba, $name! 👋',
                  style: theme.textTheme.displayMedium,
                ),
              ),
              const SizedBox(height: NutriSpacing.md),
              intakeCard,
              const SizedBox(height: NutriSpacing.md),
              LayoutBuilder(
                builder: (context, constraints) {
                  final analysis = _analysisAction(theme);
                  final chat = _chatAction(theme);
                  if (constraints.maxWidth < 600 * textScale) {
                    return Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        analysis,
                        const SizedBox(height: NutriSpacing.md),
                        chat,
                      ],
                    );
                  }
                  return IntrinsicHeight(
                    child: Row(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        Expanded(child: analysis),
                        const SizedBox(width: NutriSpacing.md),
                        Expanded(child: chat),
                      ],
                    ),
                  );
                },
              ),
              if (goals != null) ...[
                const SizedBox(height: NutriSpacing.md),
                goals,
              ],
            ],
          ),
        ),
      ),
    );
  }

  Widget _analysisAction(ThemeData theme) {
    final colors = theme.colorScheme;
    return DecoratedBox(
      decoration: BoxDecoration(
        color: colors.primary,
        borderRadius: NutriRadius.lgAll,
      ),
      child: Padding(
        padding: const EdgeInsets.all(NutriSpacing.lg),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(
              'Yemek Analizi',
              style: theme.textTheme.titleLarge?.copyWith(
                color: colors.onPrimary,
              ),
            ),
            const SizedBox(height: NutriSpacing.xs),
            Text(
              'Fotoğraf ekle veya yemeğini manuel seç.',
              style: theme.textTheme.bodyMedium?.copyWith(
                color: colors.onPrimary,
              ),
            ),
            const SizedBox(height: NutriSpacing.md),
            FilledButton.icon(
              onPressed: onAnalyze,
              icon: const Icon(Icons.camera_alt_outlined),
              label: const Text('Yemek Analiz Et'),
              style: FilledButton.styleFrom(
                backgroundColor: colors.secondary,
                foregroundColor: colors.onSecondary,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _chatAction(ThemeData theme) {
    final colors = theme.colorScheme;
    final shape = RoundedRectangleBorder(borderRadius: NutriRadius.lgAll);
    return Card(
      margin: EdgeInsets.zero,
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        customBorder: shape,
        onTap: onChat,
        child: Padding(
          padding: const EdgeInsets.all(NutriSpacing.lg),
          child: Row(
            children: [
              DecoratedBox(
                decoration: BoxDecoration(
                  color: colors.primaryContainer,
                  borderRadius: NutriRadius.mdAll,
                ),
                child: Padding(
                  padding: const EdgeInsets.all(NutriSpacing.sm),
                  child: Icon(
                    Icons.forum_outlined,
                    color: colors.onPrimaryContainer,
                  ),
                ),
              ),
              const SizedBox(width: NutriSpacing.sm),
              Expanded(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text('AI Asistan', style: theme.textTheme.titleLarge),
                    Text(
                      'Beslenme hakkında soru sor',
                      style: theme.textTheme.bodyMedium,
                    ),
                  ],
                ),
              ),
              const Icon(Icons.chevron_right),
            ],
          ),
        ),
      ),
    );
  }
}
