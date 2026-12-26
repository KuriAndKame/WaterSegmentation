
import numpy as np

from core.thresholds import (
    apply_manual_threshold,
    calculate_otsu_threshold,
    apply_otsu_threshold
)


# Тестовый массив значений индекса
index = np.array([
    [-0.5, -0.2, 0.1],
    [0.3, 0.6, 0.8],
    [0.9, np.nan, 0.0]
], dtype=np.float32)


# 1. Проверяем ручной порог
manual_mask = apply_manual_threshold(
    index,
    threshold=0.2,
    direction="greater"
)

print("Результат ручного порога:")
print(manual_mask)


# 2. Проверяем обратное направление
less_mask = apply_manual_threshold(
    index,
    threshold=0.2,
    direction="less"
)

print("\nРезультат обратного порога:")
print(less_mask)


# 3. Проверяем метод Отсу
otsu_threshold = calculate_otsu_threshold(index)

print("\nПорог Отсу:", otsu_threshold)


# 4. Проверяем автоматическое создание маски
otsu_mask, threshold = apply_otsu_threshold(
    index,
    direction="greater"
)

print("\nМаска Отсу:")
print(otsu_mask)

print("\nНайденный порог:", threshold)
