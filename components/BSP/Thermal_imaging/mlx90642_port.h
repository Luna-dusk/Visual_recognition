#ifndef MLX90642_PORT_H
#define MLX90642_PORT_H
#include "esp_err.h"
esp_err_t mlx90642_port_start(void);
void mlx90642_port_stop(void);
esp_err_t mlx90642_port_last_error(void);
#endif
