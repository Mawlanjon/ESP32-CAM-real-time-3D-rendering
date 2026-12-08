#pragma once

// Wi-Fi 配置模板：请复制本文件为 include/secrets.h 并填入你自己的 2.4GHz Wi-Fi
// 注意：include/secrets.h 已被 .gitignore 忽略，不会泄露密码到 Git 仓库
struct WifiCredential {
    const char* ssid;
    const char* pass;
};

static const WifiCredential WIFI_LIST[] = {
    {"YOUR_2.4G_WIFI_SSID", "YOUR_WIFI_PASSWORD"},
    // {"BACKUP_WIFI_SSID", "BACKUP_WIFI_PASSWORD"},
};
