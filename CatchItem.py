import cv2
import numpy as np
import math

# Диапазоны цветов в HSV
COLOR_RANGES = {
    "red": [
        (np.array([0, 120, 70]), np.array([10, 255, 255])),
        (np.array([170, 120, 70]), np.array([180, 255, 255]))
    ],
    "blue": [
        (np.array([100, 150, 0]), np.array([140, 255, 255]))
    ],
    "green": [
        (np.array([40, 70, 70]), np.array([80, 255, 255]))
    ],
    "yellow": [
        (np.array([20, 100, 100]), np.array([30, 255, 255]))
    ]
}

# Переменные для стабилизации
prev_center = None
prev_capture_points = None


def detect_color_object(frame, color_ranges):
    """Обнаруживает объект заданного цвета с улучшенной фильтрацией"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Объединяем маски для всех диапазонов цвета
    combined_mask = np.zeros(frame.shape[:2], dtype=np.uint8)

    for lower, upper in color_ranges:
        mask = cv2.inRange(hsv, lower, upper)
        combined_mask = cv2.bitwise_or(combined_mask, mask)

    # Улучшаем маску
    kernel_open = np.ones((3, 3), np.uint8)
    kernel_close = np.ones((7, 7), np.uint8)

    # Убираем шум
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel_open)
    # Заполняем дыры
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel_close)

    # Находим контуры
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    return contours, combined_mask


def get_contour_center(contour):
    """Вычисляет центр масс контура"""
    M = cv2.moments(contour)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        return (cx, cy)
    return None


def line_intersection(line1, line2):
    """Находит точку пересечения двух отрезков"""
    x1, y1 = line1[0]
    x2, y2 = line1[1]
    x3, y3 = line2[0]
    x4, y4 = line2[1]

    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-10:
        return None

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / den

    if 0 <= t <= 1 and 0 <= u <= 1:
        x = x1 + t * (x2 - x1)
        y = y1 + t * (y2 - y1)
        return (int(x), int(y))

    return None


def point_to_line_distance(point, line_start, line_end):
    """Вычисляет расстояние от точки до линии"""
    x, y = point
    x1, y1 = line_start
    x2, y2 = line_end

    # Вектор линии
    line_vec = (x2 - x1, y2 - y1)
    # Вектор от начала линии до точки
    point_vec = (x - x1, y - y1)

    # Длина линии
    line_len = math.sqrt(line_vec[0] ** 2 + line_vec[1] ** 2)
    if line_len == 0:
        return math.sqrt(point_vec[0] ** 2 + point_vec[1] ** 2)

    # Проекция point_vec на line_vec
    projection = (point_vec[0] * line_vec[0] + point_vec[1] * line_vec[1]) / line_len

    # Если проекция за пределами отрезка, возвращаем расстояние до ближайшей конечной точки
    if projection < 0:
        return math.sqrt(point_vec[0] ** 2 + point_vec[1] ** 2)
    elif projection > line_len:
        return math.sqrt((x - x2) ** 2 + (y - y2) ** 2)

    # Расстояние по формуле
    distance = abs(line_vec[0] * point_vec[1] - line_vec[1] * point_vec[0]) / line_len
    return distance


def calculate_capture_area(contour, center):
    """Вычисляет область захвата - минимальный отрезок через центр контура"""
    if center is None:
        return None, None

    cx, cy = center

    # Получаем все точки контура
    contour_points = contour.reshape(-1, 2)

    min_length = float('inf')
    best_segment = None

    # Перебираем все возможные пары точек контура
    for i in range(len(contour_points)):
        for j in range(i + 1, len(contour_points)):
            p1 = tuple(contour_points[i])
            p2 = tuple(contour_points[j])

            # Проверяем, проходит ли отрезок через центр или близко к нему
            distance_to_center = point_to_line_distance(center, p1, p2)

            # Если отрезок проходит через центр или очень близко к нему
            if distance_to_center < 5:  # Допуск 5 пикселей
                segment_length = math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)

                if segment_length < min_length:
                    min_length = segment_length
                    best_segment = (p1, p2)

    # Если не нашли отрезок, проходящий точно через центр, ищем самый близкий
    if best_segment is None:
        min_length = float('inf')
        for i in range(len(contour_points)):
            for j in range(i + 1, len(contour_points)):
                p1 = tuple(contour_points[i])
                p2 = tuple(contour_points[j])

                segment_length = math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
                distance_to_center = point_to_line_distance(center, p1, p2)

                # Учитываем и длину отрезка, и расстояние до центра
                score = segment_length + distance_to_center * 10  # Вес расстояния до центра

                if score < min_length:
                    min_length = score
                    best_segment = (p1, p2)

    return best_segment, min_length


def calculate_angles(line_points):
    """Вычисляет углы области захвата с осями"""
    if line_points is None:
        return 0, 0

    p1, p2 = line_points
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]

    # Угол с горизонтальной осью
    angle_horizontal = math.degrees(math.atan2(dy, dx))
    if angle_horizontal < 0:
        angle_horizontal += 180

    # Угол с вертикальной осью
    angle_vertical = 90 - angle_horizontal
    if angle_vertical < 0:
        angle_vertical += 180

    return angle_horizontal, angle_vertical


def stabilize_values(current_center, current_capture_points, stability_threshold):
    """Стабилизирует значения для уменьшения скачков"""
    global prev_center, prev_capture_points

    if prev_center is None:
        prev_center = current_center
        prev_capture_points = current_capture_points
        return current_center, current_capture_points

    # Стабилизация центра
    if current_center and prev_center:
        dist = math.sqrt((current_center[0] - prev_center[0]) ** 2 +
                         (current_center[1] - prev_center[1]) ** 2)
        if dist < stability_threshold:
            # Используем усредненное значение
            stabilized_center = (
                (current_center[0] + prev_center[0]) // 2,
                (current_center[1] + prev_center[1]) // 2
            )
        else:
            stabilized_center = current_center
    else:
        stabilized_center = current_center

    # Стабилизация области захвата
    stabilized_capture_points = current_capture_points
    if current_capture_points and prev_capture_points:
        # Простая стабилизация - используем предыдущие точки если изменения небольшие
        p1_curr, p2_curr = current_capture_points
        p1_prev, p2_prev = prev_capture_points

        dist1 = math.sqrt((p1_curr[0] - p1_prev[0]) ** 2 + (p1_curr[1] - p1_prev[1]) ** 2)
        dist2 = math.sqrt((p2_curr[0] - p2_prev[0]) ** 2 + (p2_curr[1] - p2_prev[1]) ** 2)

        if dist1 < stability_threshold and dist2 < stability_threshold:
            stabilized_capture_points = prev_capture_points

    prev_center = stabilized_center
    prev_capture_points = stabilized_capture_points

    return stabilized_center, stabilized_capture_points


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Ошибка подключения к камере!")
        return

    current_color = "red"
    color_names = list(COLOR_RANGES.keys())
    current_color_index = 0
    stability_threshold = 20

    print("Система детекции объекта запущена!")
    print("Управление:")
    print("  'q' - выход")
    print("  'c' - сменить цвет")
    print("  '+' - увеличить стабильность")
    print("  '-' - уменьшить стабильность")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display_frame = frame.copy()

        # Получаем диапазоны для текущего цвета
        color_ranges = COLOR_RANGES[current_color]

        # Детекция объекта
        contours, mask = detect_color_object(frame, color_ranges)

        if contours:
            # Фильтруем контуры по площади (убираем мелкие шумы)
            min_area = 500
            valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]

            if valid_contours:
                # Выбираем самый большой контур
                main_contour = max(valid_contours, key=cv2.contourArea)

                # Вычисляем центр
                center = get_contour_center(main_contour)

                if center:
                    # Вычисляем область захвата
                    capture_points, capture_length = calculate_capture_area(main_contour, center)

                    # Стабилизируем значения
                    stabilized_center, stabilized_capture_points = stabilize_values(
                        center, capture_points, stability_threshold
                    )

                    # Вычисляем углы
                    angle_horizontal, angle_vertical = calculate_angles(stabilized_capture_points)

                    cx, cy = stabilized_center

                    # 1. Отображаем контур объекта
                    cv2.drawContours(display_frame, [main_contour], -1, (0, 255, 0), 2)

                    # 2. Отображаем центр
                    cv2.circle(display_frame, stabilized_center, 6, (255, 0, 0), -1)
                    cv2.circle(display_frame, stabilized_center, 2, (255, 255, 255), -1)

                    # 3. Отображаем область захвата
                    if stabilized_capture_points:
                        p1, p2 = stabilized_capture_points
                        cv2.line(display_frame, p1, p2, (0, 0, 255), 3)

                        # Показываем конечные точки (они точно на контуре)
                        cv2.circle(display_frame, p1, 4, (0, 255, 255), -1)
                        cv2.circle(display_frame, p2, 4, (0, 255, 255), -1)

                    # 4. Вывод информации
                    info_y = 30
                    line_height = 25

                    # Текущий цвет
                    cv2.putText(display_frame, f"Color: {current_color}",
                                (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                    # Координаты центра
                    cv2.putText(display_frame, f"Center: ({cx}, {cy})",
                                (10, info_y + line_height), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                    # Углы
                    cv2.putText(display_frame, f"Angle H: {angle_horizontal:.1f} deg",
                                (10, info_y + 2 * line_height), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                    cv2.putText(display_frame, f"Angle V: {angle_vertical:.1f} deg",
                                (10, info_y + 3 * line_height), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                    # Длина области захвата
                    if stabilized_capture_points:
                        cv2.putText(display_frame, f"Length: {capture_length:.1f} px",
                                    (10, info_y + 4 * line_height), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                    # Стабильность
                    cv2.putText(display_frame, f"Stability: {stability_threshold} px",
                                (10, info_y + 5 * line_height), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)

        else:
            cv2.putText(display_frame, f"No {current_color} object detected",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Легенда
        legend_y = display_frame.shape[0] - 100
        cv2.putText(display_frame, "Green: Object Contour", (10, legend_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(display_frame, "Blue: Center Point", (10, legend_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        cv2.putText(display_frame, "Red: Capture Area", (10, legend_y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.putText(display_frame, "Yellow: End Points", (10, legend_y + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(display_frame, f"Current: {current_color}", (10, legend_y + 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # Инструкция
        cv2.putText(display_frame, "Press 'q':quit, 'c':change color, '+/-':stability",
                    (10, display_frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        cv2.imshow('Object Detection', display_frame)

        # Управление
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            # Смена цвета
            current_color_index = (current_color_index + 1) % len(color_names)
            current_color = color_names[current_color_index]
            print(f"Цвет изменен на: {current_color}")
        elif key == ord('+'):
            stability_threshold = min(50, stability_threshold + 5)
            print(f"Стабильность увеличена: {stability_threshold}")
        elif key == ord('-'):
            stability_threshold = max(5, stability_threshold - 5)
            print(f"Стабильность уменьшена: {stability_threshold}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
