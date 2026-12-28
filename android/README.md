# Realizer Android

原生客户端默认连接 [realizer.cloud](https://realizer.cloud)。发现页从
`/api/showcase` 读取视频和已发布的合集名称，例如「茶未凉」。合集内可以搜索、
置顶和分页。手机上的置顶与网页浏览器里自行整理的合集分别保存在本地。

## 本地构建

使用 JDK 17 和 Android SDK 35，在 Android Studio 中打开本目录，或设置
`ANDROID_HOME` 后在本目录运行以下命令。最低系统版本为 Android 8.0。

```sh
./gradlew testDebugUnitTest assembleDebug
```

调试安装包位于 `app/build/outputs/apk/debug/app-debug.apk`。发布构建需另行签名。
请勿提交本机 SDK 路径、签名文件、访问密钥或编译产物。

## 连接设置

连接自建服务时请使用可信的 HTTPS 地址。设置中的访问密钥会写入应用私有偏好设置，
当前未加密。应用已禁用自动备份。
