package cloud.realizer.android.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import cloud.realizer.android.data.AppSettings
import cloud.realizer.android.data.HealthInfo
import cloud.realizer.android.ui.theme.RealizerColors

@Composable
fun SettingsDialog(
    settings: AppSettings,
    health: HealthInfo?,
    healthError: String?,
    onDismiss: () -> Unit,
    onSave: (AppSettings) -> Unit
) {
    var baseUrl by remember(settings) { mutableStateOf(settings.baseUrl) }
    var accessKey by remember(settings) { mutableStateOf(settings.accessKey) }
    var apiKey by remember(settings) { mutableStateOf(settings.apiKey) }
    var region by remember(settings) { mutableStateOf(settings.region) }
    var model by remember(settings) { mutableStateOf(settings.model) }

    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = RealizerColors.Surface,
        shape = RoundedCornerShape(20.dp),
        title = {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Icon(Icons.Rounded.Tune, null, tint = RealizerColors.Mint)
                Text("连接与生成设置", color = RealizerColors.TextPrimary)
            }
        },
        text = {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                // Live service status banner
                Surface(
                    color = if (health != null) RealizerColors.MintDim else RealizerColors.ErrorSurface,
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Row(
                        modifier = Modifier.padding(12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Icon(
                            if (health != null) Icons.Rounded.CloudDone else Icons.Rounded.CloudOff,
                            contentDescription = null,
                            tint = if (health != null) RealizerColors.Mint else RealizerColors.CoralError,
                            modifier = Modifier.size(18.dp)
                        )
                        Column {
                            Text(
                                text = if (health != null) {
                                    "已连接：${health.provider} · ${health.llm}"
                                } else {
                                    healthError ?: "未连接"
                                },
                                style = MaterialTheme.typography.labelLarge,
                                color = if (health != null) RealizerColors.Mint else RealizerColors.CoralError
                            )
                            if (health != null) {
                                Text(
                                    text = if (health.isHosted) "云端托管模式 · 无需配置密钥即可直接使用"
                                    else if (health.mode == "p2") "需填写服务端 Access Key"
                                    else "BYOK 模式 · 需填写 MiniMax API Key",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = RealizerColors.TextSecondary
                                )
                            }
                        }
                    }
                }

                OutlinedTextField(
                    value = baseUrl,
                    onValueChange = { baseUrl = it },
                    label = { Text("服务器地址") },
                    placeholder = { Text("https://realizer.cloud") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(12.dp)
                )

                // Model selector
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("默认视频模型", style = MaterialTheme.typography.labelMedium, color = RealizerColors.TextSecondary)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf(
                            "auto" to "智能选择",
                            "MiniMax-H3-Highspeed" to "H3 快速",
                            "MiniMax-H3" to "H3 标准"
                        ).forEach { (id, label) ->
                            val selected = model == id
                            Surface(
                                onClick = { model = id },
                                color = if (selected) RealizerColors.MintDim else RealizerColors.Background,
                                shape = RoundedCornerShape(10.dp),
                                border = BorderStroke(1.dp, if (selected) RealizerColors.Mint else RealizerColors.Border)
                            ) {
                                Text(
                                    label,
                                    color = if (selected) RealizerColors.Mint else RealizerColors.TextPrimary,
                                    style = MaterialTheme.typography.labelLarge,
                                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp)
                                )
                            }
                        }
                    }
                }

                if (health == null || health.accessKeyRequired || accessKey.isNotBlank()) {
                    OutlinedTextField(
                        value = accessKey,
                        onValueChange = { accessKey = it },
                        label = { Text("Access Key（可选）") },
                        singleLine = true,
                        visualTransformation = PasswordVisualTransformation(),
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(12.dp)
                    )
                }

                if (health != null && health.mode != "p2") {
                    OutlinedTextField(
                        value = apiKey,
                        onValueChange = { apiKey = it },
                        label = { Text("MiniMax API Key") },
                        singleLine = true,
                        visualTransformation = PasswordVisualTransformation(),
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(12.dp)
                    )

                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf("global" to "国际站", "cn" to "中国大陆").forEach { (id, label) ->
                            val selected = region == id
                            Surface(
                                onClick = { region = id },
                                color = if (selected) RealizerColors.MintDim else RealizerColors.Background,
                                shape = RoundedCornerShape(10.dp),
                                border = BorderStroke(1.dp, if (selected) RealizerColors.Mint else RealizerColors.Border)
                            ) {
                                Text(
                                    label,
                                    color = if (selected) RealizerColors.Mint else RealizerColors.TextPrimary,
                                    style = MaterialTheme.typography.labelLarge,
                                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp)
                                )
                            }
                        }
                    }
                }
            }
        },
        confirmButton = {
            Button(
                onClick = {
                    onSave(
                        AppSettings(
                            baseUrl = baseUrl,
                            accessKey = accessKey,
                            apiKey = apiKey,
                            region = region,
                            model = model
                        )
                    )
                },
                colors = ButtonDefaults.buttonColors(
                    containerColor = RealizerColors.Mint,
                    contentColor = RealizerColors.OnMint
                ),
                shape = RoundedCornerShape(10.dp)
            ) {
                Text("保存并重连", fontWeight = FontWeight.Bold)
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text("关闭", color = RealizerColors.TextSecondary)
            }
        }
    )
}
