#include <Arduino.h>
#include <WiFi.h>
#include <WiFiMulti.h>
#include <ESPmDNS.h>
#include "esp_camera.h"
#include "esp_http_server.h"

// ============================================================================
// 多组 2.4G Wi-Fi 配置（ESP32 不支持 5G 频段）
// 敏感账号密码存放在被 .gitignore 忽略的 include/secrets.h 中；
// 首次拉取代码请复制 include/secrets.example.h 为 include/secrets.h 后修改。
// ============================================================================
#if __has_include("secrets.h")
#include "secrets.h"
#else
#include "secrets.example.h"
#endif

// 固定局域网域名：无论换哪台路由器，统一访问 http://esp32cam.local/stream
static const char* MDNS_HOST = "esp32cam";

WiFiMulti wifiMulti;

// 标准双 Type-C 版 ESP32-S3 N16R8 CAM 引脚定义（兼容 ESP32-S3-EYE）
#define PWDN_GPIO_NUM  -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM  15
#define SIOD_GPIO_NUM   4
#define SIOC_GPIO_NUM   5
#define Y9_GPIO_NUM    16
#define Y8_GPIO_NUM    17
#define Y7_GPIO_NUM    18
#define Y6_GPIO_NUM    12
#define Y5_GPIO_NUM    10
#define Y4_GPIO_NUM     8
#define Y3_GPIO_NUM     9
#define Y2_GPIO_NUM    11
#define VSYNC_GPIO_NUM  6
#define HREF_GPIO_NUM   7
#define PCLK_GPIO_NUM  13

static const char* STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=frame";
static const char* STREAM_HEADER_FMT = "\r\n--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

static esp_err_t stream_handler(httpd_req_t* req) {
    camera_fb_t* fb = nullptr;
    char hdr_buf[96];
    esp_err_t res = httpd_resp_set_type(req, STREAM_CONTENT_TYPE);
    if (res != ESP_OK) return res;

    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

    while (true) {
        fb = esp_camera_fb_get();
        if (!fb) {
            Serial.println("采集图像失败");
            return ESP_FAIL;
        }

        // 合并边界与头信息为一次发送，再紧跟 JPEG 负载
        int hlen = snprintf(hdr_buf, sizeof(hdr_buf), STREAM_HEADER_FMT, fb->len);
        res = httpd_resp_send_chunk(req, hdr_buf, hlen);
        if (res == ESP_OK) {
            res = httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len);
        }

        esp_camera_fb_return(fb);
        if (res != ESP_OK) break;
    }
    return res;
}

void startStreamServer() {
    httpd_config_t config = HTTPD_DEFAULT_CONFIG();
    config.server_port = 80;

    httpd_uri_t stream_uri = {
        .uri      = "/stream",
        .method   = HTTP_GET,
        .handler  = stream_handler,
        .user_ctx = nullptr
    };

    httpd_handle_t server = nullptr;
    if (httpd_start(&server, &config) == ESP_OK) {
        httpd_register_uri_handler(server, &stream_uri);
    }
}

void setup() {
    Serial.begin(115200);
    Serial.setDebugOutput(false);

    camera_config_t cfg = {};
    cfg.ledc_channel = LEDC_CHANNEL_0;
    cfg.ledc_timer   = LEDC_TIMER_0;
    cfg.pin_d0 = Y2_GPIO_NUM;   cfg.pin_d1 = Y3_GPIO_NUM;
    cfg.pin_d2 = Y4_GPIO_NUM;   cfg.pin_d3 = Y5_GPIO_NUM;
    cfg.pin_d4 = Y6_GPIO_NUM;   cfg.pin_d5 = Y7_GPIO_NUM;
    cfg.pin_d6 = Y8_GPIO_NUM;   cfg.pin_d7 = Y9_GPIO_NUM;
    cfg.pin_xclk  = XCLK_GPIO_NUM;
    cfg.pin_pclk  = PCLK_GPIO_NUM;
    cfg.pin_vsync = VSYNC_GPIO_NUM;
    cfg.pin_href  = HREF_GPIO_NUM;
    cfg.pin_sccb_sda = SIOD_GPIO_NUM;
    cfg.pin_sccb_scl = SIOC_GPIO_NUM;
    cfg.pin_pwdn  = PWDN_GPIO_NUM;
    cfg.pin_reset = RESET_GPIO_NUM;
    cfg.xclk_freq_hz = 20000000;
    cfg.pixel_format = PIXFORMAT_JPEG;

    // 640x480 高清 VGA + 双缓冲 + 丢旧帧保画质与连接稳定
    cfg.frame_size   = FRAMESIZE_VGA;
    cfg.jpeg_quality = 12;
    cfg.fb_count     = 2;
    cfg.fb_location  = CAMERA_FB_IN_PSRAM;
    cfg.grab_mode    = CAMERA_GRAB_LATEST;

    if (esp_camera_init(&cfg) != ESP_OK) {
        Serial.println("摄像头初始化失败，请检查排线或 PSRAM 配置");
        return;
    }

    // OV2640 室内高清抗频闪配置（低噪点、色彩稳）
    sensor_t* s = esp_camera_sensor_get();
    if (s) {
        s->set_exposure_ctrl(s, 1);              // 自动曝光
        s->set_aec2(s, 1);                       // 开启 DSP 稳定曝光，画质更细腻
        s->set_ae_level(s, 0);
        s->set_gain_ctrl(s, 1);                  // 自动增益
        s->set_gainceiling(s, (gainceiling_t)2); // 限制 4x 增益，画面干净低噪点
        s->set_whitebal(s, 1);                   // 自动白平衡
        s->set_awb_gain(s, 1);
        s->set_bpc(s, 1);                        // 坏点校正
        s->set_wpc(s, 1);                        // 白点校正
        s->set_lenc(s, 1);                       // 镜头暗角校正
    }

    // 注册多组 2.4G Wi-Fi
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false); // 关闭 Wi-Fi 省电，画面更稳
    for (const auto& cred : WIFI_LIST) {
        if (cred.ssid && strlen(cred.ssid) > 0) {
            wifiMulti.addAP(cred.ssid, cred.pass);
        }
    }

    Serial.print("正在扫描并连接已知 Wi-Fi");
    while (wifiMulti.run(5000) != WL_CONNECTED) {
        delay(500);
        Serial.print(".");
    }

    Serial.printf("\n已连上 Wi-Fi: %s (RSSI: %d dBm)\n", WiFi.SSID().c_str(), WiFi.RSSI());

    if (MDNS.begin(MDNS_HOST)) {
        MDNS.addService("http", "tcp", 80);
        Serial.printf("mDNS 就绪！固定地址: http://%s.local/stream\n", MDNS_HOST);
    } else {
        Serial.println("mDNS 启动失败，请直接使用下方 IP 访问");
    }

    startStreamServer();
    Serial.printf("图传已启动！IP 地址: http://%s/stream\n", WiFi.localIP().toString().c_str());
}

void loop() {
    // 断线自动重连到当前可用的已知 Wi-Fi
    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("Wi-Fi 断开，正在自动重连...");
        if (wifiMulti.run(5000) == WL_CONNECTED) {
            Serial.printf("重连成功: %s -> http://%s/stream\n",
                          WiFi.SSID().c_str(), WiFi.localIP().toString().c_str());
        }
    }
    delay(2000);
}
