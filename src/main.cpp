
#include <Arduino.h>
#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ST7789.h>

#define TFT_DC    8
#define TFT_RST   9
#define TFT_MOSI 11
#define TFT_SCLK 12

SPIClass spi(FSPI);
Adafruit_ST7789 tft(&spi, -1, TFT_DC, TFT_RST);

GFXcanvas16 eye(108, 112);

// Estados emocionais
enum Emotion {
    NORMAL,
    HAPPY,
    SAD,
    ANGRY,
    CURIOUS,
    SCARED,
    SLEEPY
};

Emotion emotion = NORMAL;

const char* emotionNames[] = {
    "Normal",
    "Happy",
    "Sad",
    "Angry",
    "Curious",
    "Scared",
    "Sleepy"
};

bool automatic = false;

int eyeX = 0;
int eyeY = 0;
int targetX = 0;
int targetY = 0;

unsigned long nextLook = 0;
unsigned long nextBlink = 0;
unsigned long nextEmotion = 0;
unsigned long lastFrame = 0;

unsigned long blinkStart = 0;
bool blinking = false;
bool redraw = true;

int moveTowards(int current, int target) {
    if (current < target) return current + 1;
    if (current > target) return current - 1;
    return current;
}

// Alterar emocao
void setEmotion(Emotion newEmotion) {
    emotion = newEmotion;
    redraw = true;

    Serial.print("Emotion: ");
    Serial.println(emotionNames[emotion]);
}

// Desenhar um olho
void drawEye(bool left, float blink) {
    eye.fillScreen(ST77XX_BLACK);

    int cx = 54 + eyeX;
    int cy = 56 + eyeY;

    int w = 52;
    int h = 70;
    int radius = 15;

    switch (emotion) {
        case NORMAL:
            break;

        case HAPPY:
            h = 48;
            break;

        case SAD:
            h = 54;
            break;

        case ANGRY:
            h = 59;
            break;

        case CURIOUS:
            h = left ? 78 : 39;
            break;

        case SCARED:
            w = 64;
            h = 88;
            radius = 28;
            break;

        case SLEEPY:
            h = 14;
            break;
    }

    h = max(4, (int)(h * blink));

    int x = cx - w / 2;
    int y = cy - h / 2;

    // Olhos felizes em arco
    if (emotion == HAPPY && blink > 0.2f) {
        for (int i = -24; i <= 24; i++) {
            float p = i / 24.0f;

            int arcY = cy
                + (int)((24 * p * p - 12) * blink);

            eye.fillCircle(
                cx + i, arcY, 5, ST77XX_YELLOW
            );
        }
    }
    else {
        eye.fillRoundRect(
            x, y, w, h,
            min(radius, h / 2),
            ST77XX_YELLOW
        );
    }

    // Sobrancelhas emocionais
    if ((emotion == ANGRY || emotion == SAD)
        && blink > 0.3f) {

        int cut = (int)(20 * blink);

        bool slope = emotion == ANGRY
            ? left
            : !left;

        eye.fillTriangle(
            x, y,
            x + w - 1, y,
            slope ? x + w - 1 : x,
            y + cut,
            ST77XX_BLACK
        );
    }

    tft.drawRGBBitmap(
        left ? 10 : 122,
        64,
        eye.getBuffer(),
        108,
        112
    );
}

// Comandos recebidos pela porta serie
void handleSerial() {
    while (Serial.available()) {
        char command = Serial.read();

        if (command >= '0' && command <= '6') {
            automatic = false;
            setEmotion((Emotion)(command - '0'));
        }

        if (command == '7') {
            automatic = true;
            nextEmotion = millis();
            Serial.println("Automatic mode");
        }
    }
}

void setup() {
    Serial.begin(115200);

    spi.begin(TFT_SCLK, -1, TFT_MOSI, -1);

    tft.init(240, 240, SPI_MODE3);
    tft.setSPISpeed(8000000);
    tft.fillScreen(ST77XX_BLACK);

    nextLook = millis() + 2000;
    nextBlink = millis() + 3000;

    Serial.println("Octopus Emotion System V2");
    Serial.println("0 - Normal");
    Serial.println("1 - Happy");
    Serial.println("2 - Sad");
    Serial.println("3 - Angry");
    Serial.println("4 - Curious");
    Serial.println("5 - Scared");
    Serial.println("6 - Sleepy");
    Serial.println("7 - Automatic");
}

void loop() {
    unsigned long now = millis();

    handleSerial();

    // Emocoes automaticas
    if (automatic && now >= nextEmotion) {
        setEmotion((Emotion)random(0, 7));
        nextEmotion = now + random(4000, 8000);
    }

    // Escolher direcao do olhar
    if (now >= nextLook) {
        targetX = random(-10, 11);
        targetY = random(-6, 7);

        nextLook = now + random(2000, 5000);
    }

    // Iniciar pestanejo
    if (!blinking && now >= nextBlink) {
        blinking = true;
        blinkStart = now;
    }

    if (now - lastFrame < 50) return;

    lastFrame = now;

    int oldX = eyeX;
    int oldY = eyeY;

    eyeX = moveTowards(eyeX, targetX);
    eyeY = moveTowards(eyeY, targetY);

    float blink = 1.0f;

    if (blinking) {
        unsigned long elapsed = now - blinkStart;

        if (elapsed >= 300) {
            blinking = false;
            nextBlink = now + random(3000, 7000);
        }
        else {
            float progress = elapsed / 300.0f;

            blink = max(
                0.05f,
                abs(2.0f * progress - 1.0f)
            );
        }

        redraw = true;
    }

    if (redraw || oldX != eyeX || oldY != eyeY) {
        drawEye(true, blink);
        drawEye(false, blink);
        redraw = false;
    }
}
