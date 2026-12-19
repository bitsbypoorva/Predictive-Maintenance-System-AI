// ADXL345 -> Arduino Uno (I2C) -> UART streaming at a fixed 400 Hz.
// Output: one CSV line per sample: "x,y,z" in raw LSB (full-res mode, +/-2g, ~256 LSB/g)
// On startup the sketch looks for the sensor at 0x53 (SDO=GND) and 0x1D (SDO=VCC).
// If it is not found it prints "ERROR: ..." every second instead of streaming.
#include <Wire.h>

uint8_t ADXL_ADDR = 0x53;
const uint8_t REG_DEVID = 0x00;
const uint8_t REG_BW_RATE = 0x2C;
const uint8_t REG_POWER_CTL = 0x2D;
const uint8_t REG_DATA_FORMAT = 0x31;
const uint8_t REG_DATAX0 = 0x32;

const unsigned long SAMPLE_PERIOD_US = 2500;  // 400 Hz
unsigned long nextSample;

void writeReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(ADXL_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

bool readReg(uint8_t addr, uint8_t reg, uint8_t &val) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(addr, (uint8_t)1) != 1) return false;
  val = Wire.read();
  return true;
}

bool probe(uint8_t addr) {
  uint8_t id = 0;
  return readReg(addr, REG_DEVID, id) && id == 0xE5;   // ADXL345 device ID
}

bool readXYZ(int16_t &x, int16_t &y, int16_t &z) {
  Wire.beginTransmission(ADXL_ADDR);
  Wire.write(REG_DATAX0);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(ADXL_ADDR, (uint8_t)6) != 6) return false;
  x = Wire.read() | (Wire.read() << 8);
  y = Wire.read() | (Wire.read() << 8);
  z = Wire.read() | (Wire.read() << 8);
  return true;
}

void setup() {
  Serial.begin(115200);
  Wire.begin();
  Wire.setClock(400000);              // I2C fast mode

  if (probe(0x53))      ADXL_ADDR = 0x53;
  else if (probe(0x1D)) ADXL_ADDR = 0x1D;
  else {
    while (true) {
      Serial.println("ERROR: ADXL345 not found - check SDA/SCL/VCC/GND/CS wiring");
      delay(1000);
    }
  }

  writeReg(REG_DATA_FORMAT, 0x08);    // FULL_RES, +/-2g
  writeReg(REG_BW_RATE, 0x0C);        // 400 Hz output data rate
  writeReg(REG_POWER_CTL, 0x08);      // measurement mode
  delay(100);
  Serial.println("READY");
  nextSample = micros();
}

void loop() {
  if ((long)(micros() - nextSample) >= 0) {
    nextSample += SAMPLE_PERIOD_US;
    int16_t x, y, z;
    if (readXYZ(x, y, z)) {
      Serial.print(x); Serial.print(',');
      Serial.print(y); Serial.print(',');
      Serial.println(z);
    }
  }
}
