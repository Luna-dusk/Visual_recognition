#include "mlx90642_port.h"
#include "MLX90642.h"
#include "thermal_config.h"
#include "camera_pins.h"
#include "LED.h"

#include "driver/i2c_master.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"

#if !CONFIG_SCCB_HARDWARE_I2C_DRIVER_NEW
#error "MLX90642 and OV2640 must both use the ESP-IDF new I2C driver"
#endif

#if CONFIG_SCCB_HARDWARE_I2C_PORT1
#define THERMAL_I2C_PORT I2C_NUM_0
#else
#define THERMAL_I2C_PORT I2C_NUM_1
#endif

static i2c_master_bus_handle_t s_bus;
static i2c_master_dev_handle_t s_device;
static esp_err_t s_last_error;
// Only the thermal acquisition task calls the vendor library / this port.
static uint8_t s_read_bytes[(MLX90642_TOTAL_NUMBER_OF_PIXELS + 1) * 2];

static bool pins_valid(void)
{
    const int reserved[] = {
        LED_GPIO_PIN, RGB_CAM_PIN_XCLK, RGB_CAM_PIN_SIOD, RGB_CAM_PIN_SIOC,
        RGB_CAM_PIN_D0, RGB_CAM_PIN_D1, RGB_CAM_PIN_D2, RGB_CAM_PIN_D3,
        RGB_CAM_PIN_D4, RGB_CAM_PIN_D5, RGB_CAM_PIN_D6, RGB_CAM_PIN_D7,
        RGB_CAM_PIN_VSYNC, RGB_CAM_PIN_HREF, RGB_CAM_PIN_PCLK,
        RGB_CAM_PIN_PWDN, RGB_CAM_PIN_RESET,
    };
    if (THERMAL_PIN_SDA == THERMAL_PIN_SCL ||
        !GPIO_IS_VALID_OUTPUT_GPIO(THERMAL_PIN_SDA) ||
        !GPIO_IS_VALID_OUTPUT_GPIO(THERMAL_PIN_SCL)) return false;
    for (size_t i = 0; i < sizeof(reserved) / sizeof(reserved[0]); ++i) {
        if (reserved[i] == THERMAL_PIN_SDA || reserved[i] == THERMAL_PIN_SCL) return false;
    }
    return true;
}

void mlx90642_port_stop(void)
{
    if (s_device) { i2c_master_bus_rm_device(s_device); s_device = NULL; }
    if (s_bus) { i2c_del_master_bus(s_bus); s_bus = NULL; }
}

esp_err_t mlx90642_port_start(void)
{
    if (s_bus || s_device) return ESP_ERR_INVALID_STATE;
    if (!pins_valid()) return ESP_ERR_INVALID_ARG;
    i2c_master_bus_config_t bus = {
        // Camera owns port 1 in current sdkconfig; keep the other port separate.
        .i2c_port = THERMAL_I2C_PORT,
        .sda_io_num = THERMAL_PIN_SDA,
        .scl_io_num = THERMAL_PIN_SCL,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,
    };
    s_last_error = i2c_new_master_bus(&bus, &s_bus);
    if (s_last_error != ESP_OK) return s_last_error;
    // An optional, absent sensor is normal. IDF probe returns NOT_FOUND without
    // printing the transaction NACK errors emitted by ordinary reads/writes.
    s_last_error = i2c_master_probe(s_bus, THERMAL_I2C_ADDRESS, THERMAL_I2C_TIMEOUT_MS);
    if (s_last_error != ESP_OK) {
        mlx90642_port_stop();
        return s_last_error;
    }
    i2c_device_config_t device = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = THERMAL_I2C_ADDRESS,
        .scl_speed_hz = THERMAL_I2C_HZ,
    };
    s_last_error = i2c_master_bus_add_device(s_bus, &device, &s_device);
    if (s_last_error != ESP_OK) mlx90642_port_stop();
    return s_last_error;
}

esp_err_t mlx90642_port_last_error(void) { return s_last_error; }

static int result(esp_err_t err)
{
    s_last_error = err;
    return err == ESP_OK ? 0 : -MLX90642_NACK_ERR;
}

int MLX90642_I2CRead(uint8_t address, uint16_t start, uint16_t words, uint16_t *data)
{
    if (!s_device || address != THERMAL_I2C_ADDRESS || !data || !words ||
        words > MLX90642_TOTAL_NUMBER_OF_PIXELS + 1 || (start & 1)) {
        s_last_error = ESP_ERR_INVALID_ARG;
        return -MLX90642_INVAL_VAL_ERR;
    }
    const uint8_t reg[] = {start >> 8, start & 0xff};
    esp_err_t err = i2c_master_transmit_receive(s_device, reg, sizeof(reg),
                                             s_read_bytes, words * 2, THERMAL_I2C_TIMEOUT_MS);
    if (err != ESP_OK) return result(err);
    // Sensor addresses are byte addresses, words on the bus are big-endian.
    for (size_t i = 0; i < words; ++i) data[i] = ((uint16_t)s_read_bytes[2*i] << 8) | s_read_bytes[2*i+1];
    return result(ESP_OK);
}

int MLX90642_Config(uint8_t address, uint16_t reg, uint16_t value)
{
    if (!s_device || address != THERMAL_I2C_ADDRESS) return result(ESP_ERR_INVALID_ARG);
    // Configuration is a six-byte opcode/address/value command, not a RAM write.
    const uint8_t command[] = {MLX90642_CONFIG_OPCODE >> 8, MLX90642_CONFIG_OPCODE & 0xff,
                               reg >> 8, reg & 0xff, value >> 8, value & 0xff};
    esp_err_t err = i2c_master_transmit(s_device, command, sizeof(command), THERMAL_I2C_TIMEOUT_MS);
    if (err != ESP_OK) return result(err);
    // Datasheet allows up to 500 ms before an EEPROM setting takes effect.
    MLX90642_Wait_ms(550);
    uint16_t actual;
    int rc = MLX90642_I2CRead(address, reg == MLX90642_REFLECTED_TEMP_ADDRESS ? 0x2E1C : reg, 1, &actual);
    if (rc < 0) return rc;
    return actual == value ? 0 : -MLX90642_INVAL_VAL_ERR;
}

int MLX90642_I2CCmd(uint8_t address, uint16_t command)
{
    if (!s_device || address != THERMAL_I2C_ADDRESS) return result(ESP_ERR_INVALID_ARG);
    const uint8_t bytes[] = {MLX90642_CMD_OPCODE >> 8, MLX90642_CMD_OPCODE & 0xff,
                             command >> 8, command & 0xff};
    return result(i2c_master_transmit(s_device, bytes, sizeof(bytes), THERMAL_I2C_TIMEOUT_MS));
}

int MLX90642_WakeUp(uint8_t address)
{
    if (!s_device || address != THERMAL_I2C_ADDRESS) return result(ESP_ERR_INVALID_ARG);
    const uint8_t command = 0x57;
    return result(i2c_master_transmit(s_device, &command, 1, THERMAL_I2C_TIMEOUT_MS));
}

void MLX90642_Wait_ms(uint16_t time_ms)
{
    TickType_t ticks = pdMS_TO_TICKS(time_ms);
    vTaskDelay(ticks ? ticks : 1);
}
