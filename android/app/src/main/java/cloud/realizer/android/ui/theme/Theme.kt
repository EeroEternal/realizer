package cloud.realizer.android.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

object RealizerColors {
    val Background = Color(0xFF0C0D0F)
    val Surface = Color(0xFF14161A)
    val SurfaceVariant = Color(0xFF1C2026)
    val SurfaceElevated = Color(0xFF22272F)
    val Border = Color(0xFF2C313A)
    val Mint = Color(0xFFB9F6C9)
    val MintDim = Color(0xFF1A3324)
    val OnMint = Color(0xFF102518)
    val TextPrimary = Color(0xFFF6F7F8)
    val TextSecondary = Color(0xFFA7AEB6)
    val TextMuted = Color(0xFF7B838D)
    val CoralError = Color(0xFFFFA79B)
    val ErrorSurface = Color(0xFF341A18)
    val WarningAmber = Color(0xFFFFD580)
}

private val RealizerDarkScheme = darkColorScheme(
    primary = RealizerColors.Mint,
    onPrimary = RealizerColors.OnMint,
    primaryContainer = RealizerColors.MintDim,
    onPrimaryContainer = RealizerColors.Mint,
    secondary = Color(0xFF91D9A8),
    onSecondary = RealizerColors.OnMint,
    background = RealizerColors.Background,
    onBackground = RealizerColors.TextPrimary,
    surface = RealizerColors.Surface,
    onSurface = RealizerColors.TextPrimary,
    surfaceVariant = RealizerColors.SurfaceVariant,
    onSurfaceVariant = RealizerColors.TextSecondary,
    outline = RealizerColors.Border,
    error = RealizerColors.CoralError,
    onError = Color(0xFF3A0A06)
)

private val RealizerTypography = Typography(
    headlineLarge = TextStyle(
        fontWeight = FontWeight.Bold,
        fontSize = 30.sp,
        lineHeight = 38.sp,
        letterSpacing = (-0.5).sp
    ),
    headlineMedium = TextStyle(
        fontWeight = FontWeight.Bold,
        fontSize = 24.sp,
        lineHeight = 32.sp,
        letterSpacing = (-0.3).sp
    ),
    titleLarge = TextStyle(
        fontWeight = FontWeight.SemiBold,
        fontSize = 20.sp,
        lineHeight = 26.sp
    ),
    titleMedium = TextStyle(
        fontWeight = FontWeight.SemiBold,
        fontSize = 16.sp,
        lineHeight = 22.sp
    ),
    bodyLarge = TextStyle(
        fontWeight = FontWeight.Normal,
        fontSize = 15.sp,
        lineHeight = 22.sp
    ),
    bodyMedium = TextStyle(
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 20.sp
    ),
    labelLarge = TextStyle(
        fontWeight = FontWeight.SemiBold,
        fontSize = 14.sp,
        lineHeight = 20.sp
    ),
    labelMedium = TextStyle(
        fontWeight = FontWeight.Medium,
        fontSize = 12.sp,
        lineHeight = 16.sp
    )
)

@Composable
fun RealizerTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = RealizerDarkScheme,
        typography = RealizerTypography,
        content = content
    )
}
