import math
import random


# Фиксируем случайность, чтобы при каждом запуске
# программа начинала с одинаковых случайных весов.
random.seed(7)


# Это маленький учебный набор текстов.
# В обоих примерах есть слово "ест", но правильное
# продолжение зависит от предыдущего слова.
TRAINING_TEXTS = [
    "кошка ест корм",
    "собака ест мясо",
]

# В каждом векторе слова будет 8 координат.
VECTOR_SIZE = 8

# Внутри FFN вектор временно расширяется до 16 координат.
HIDDEN_SIZE = 16

# Скорость изменения весов.
LEARNING_RATE = 0.03

# Сколько раз модель пройдёт по обучающему тексту.
EPOCHS = 2500


# Превращаем каждый текст в отдельный список токенов.
training_sequences = []

for text in TRAINING_TEXTS:
    sequence = text.lower().split()
    training_sequences.append(sequence)

# Собираем все токены в один список,
# чтобы построить общий словарь модели.
tokens = []

for sequence in training_sequences:
    for word in sequence:
        tokens.append(word)

# Создаём словарь уникальных токенов.
# dict.fromkeys сохраняет порядок их первого появления.
vocabulary = list(dict.fromkeys(tokens))

# Каждому токену назначаем числовой индекс.
word_to_index = {}

for index, word in enumerate(vocabulary):
    word_to_index[word] = index


def create_random_vector(size):
    """Создаёт вектор из маленьких случайных чисел."""

    vector = []

    for _ in range(size):
        vector.append(random.uniform(-0.1, 0.1))

    return vector


def create_zero_vector(size):
    """Создаёт вектор, заполненный нулями."""

    vector = []

    for _ in range(size):
        vector.append(0.0)

    return vector


def create_zero_matrix(rows, columns):
    """Создаёт матрицу, заполненную нулями."""

    matrix = []

    for _ in range(rows):
        matrix.append(create_zero_vector(columns))

    return matrix


def create_layer(input_size, output_size):
    """
    Создаёт веса и смещения линейного слоя.

    У каждого выходного нейрона есть:
    - свой вектор весов длиной input_size;
    - одно смещение.
    """

    weights = []
    biases = []

    # Xavier initialization подбирает размер случайных весов
    # под размеры входа и выхода. Это помогает градиентам
    # не исчезать в глубине модели.
    weight_limit = math.sqrt(
        6 / (input_size + output_size)
    )

    # Повторяем создание весов для каждого выходного нейрона.
    for _ in range(output_size):
        neuron_weights = []

        for _ in range(input_size):
            neuron_weights.append(
                random.uniform(-weight_limit, weight_limit)
            )

        weights.append(neuron_weights)
        biases.append(0.0)

    return weights, biases


def dot_product(vector_a, vector_b):
    """
    Перемножает соответствующие координаты
    двух векторов и складывает результаты.
    """

    total = 0.0

    for number_a, number_b in zip(vector_a, vector_b):
        total += number_a * number_b

    return total


def linear_layer(input_vector, weights, biases):
    """
    Выполняет прямой проход через линейный слой:

    output = input × weights + bias
    """

    output_vector = []

    # Одна строка weights принадлежит одному выходному нейрону.
    for neuron_weights, neuron_bias in zip(weights, biases):
        value = dot_product(input_vector, neuron_weights)
        value += neuron_bias
        output_vector.append(value)

    return output_vector


def relu(vector):
    """Заменяет отрицательные числа нулями."""

    result = []

    for number in vector:
        if number > 0:
            result.append(number)
        else:
            result.append(0.0)

    return result


def softmax(numbers):
    """
    Превращает оценки в вероятности.

    Каждая вероятность будет от 0 до 1,
    а сумма всех вероятностей будет равна 1.
    """

    # Вычитание максимума защищает math.exp
    # от слишком больших чисел.
    largest_number = max(numbers)

    exponential_numbers = []

    for number in numbers:
        exponential_numbers.append(
            math.exp(number - largest_number)
        )

    total = sum(exponential_numbers)
    probabilities = []

    for number in exponential_numbers:
        probabilities.append(number / total)

    return probabilities


def create_position_vector(position, vector_size):
    """
    Превращает номер позиции в синусоидальный вектор.
    """

    position_vector = []

    for coordinate in range(vector_size):
        # Координаты sin и cos объединены в пары.
        frequency_index = coordinate // 2

        # Каждая следующая пара меняется медленнее предыдущей.
        denominator = 10000 ** (
            2 * frequency_index / vector_size
        )

        angle = position / denominator

        # Чётные координаты используют sin.
        if coordinate % 2 == 0:
            value = math.sin(angle)

        # Нечётные координаты используют cos.
        else:
            value = math.cos(angle)

        position_vector.append(value)

    return position_vector


# Создаём обучаемый вектор для каждого слова.
embeddings = {}

for word in vocabulary:
    embeddings[word] = create_random_vector(VECTOR_SIZE)


# Отдельные слои создают Query, Key и Value.
query_weights, query_biases = create_layer(
    VECTOR_SIZE,
    VECTOR_SIZE
)

key_weights, key_biases = create_layer(
    VECTOR_SIZE,
    VECTOR_SIZE
)

value_weights, value_biases = create_layer(
    VECTOR_SIZE,
    VECTOR_SIZE
)


# Первый слой FFN расширяет вектор.
ffn_weights_1, ffn_biases_1 = create_layer(
    VECTOR_SIZE,
    HIDDEN_SIZE
)

# Второй слой FFN возвращает исходный размер.
ffn_weights_2, ffn_biases_2 = create_layer(
    HIDDEN_SIZE,
    VECTOR_SIZE
)


# Выходной слой создаёт по одной оценке
# для каждого слова словаря.
output_weights, output_biases = create_layer(
    VECTOR_SIZE,
    len(vocabulary)
)


def forward(input_tokens):
    """
    Полный прямой проход:

    токены
    → embedding + position
    → Query, Key, Value
    → Attention
    → FFN
    → оценки словаря
    → вероятности
    """

    positioned_vectors = []

    # Добавляем к каждому вектору слова его позицию.
    for position, word in enumerate(input_tokens):
        word_vector = embeddings[word]
        position_vector = create_position_vector(
            position,
            VECTOR_SIZE
        )

        positioned_vector = []

        for word_number, position_number in zip(
            word_vector,
            position_vector
        ):
            positioned_vector.append(
                word_number + position_number
            )

        positioned_vectors.append(positioned_vector)

    queries = []
    keys = []
    values = []

    # Создаём Query, Key и Value каждого токена.
    for positioned_vector in positioned_vectors:
        queries.append(
            linear_layer(
                positioned_vector,
                query_weights,
                query_biases
            )
        )

        keys.append(
            linear_layer(
                positioned_vector,
                key_weights,
                key_biases
            )
        )

        values.append(
            linear_layer(
                positioned_vector,
                value_weights,
                value_biases
            )
        )

    attention_weights_by_position = []
    context_vectors = []
    scale = math.sqrt(VECTOR_SIZE)

    # Вычисляем Attention отдельно для каждой позиции.
    for current_position in range(len(input_tokens)):
        scores = []

        # GPT может смотреть только на себя
        # и на предыдущие токены.
        for viewed_position in range(current_position + 1):
            score = dot_product(
                queries[current_position],
                keys[viewed_position]
            )

            score = score / scale
            scores.append(score)

        # Превращаем оценки совпадения в важности.
        attention_weights = softmax(scores)
        attention_weights_by_position.append(attention_weights)

        # Начинаем контекстный вектор с нулей.
        context_vector = create_zero_vector(VECTOR_SIZE)

        # Складываем Value доступных слов
        # с учётом найденной важности.
        for viewed_position in range(current_position + 1):
            importance = attention_weights[viewed_position]
            viewed_value = values[viewed_position]

            for coordinate in range(VECTOR_SIZE):
                context_vector[coordinate] += (
                    importance * viewed_value[coordinate]
                )

        context_vectors.append(context_vector)

    hidden_before_relu = []
    hidden_vectors = []
    ffn_outputs = []
    logits_by_position = []
    probabilities_by_position = []

    # Пропускаем каждый контекстный вектор
    # через FFN и выходной слой.
    for context_vector in context_vectors:
        hidden_raw = linear_layer(
            context_vector,
            ffn_weights_1,
            ffn_biases_1
        )

        hidden_vector = relu(hidden_raw)

        ffn_output = linear_layer(
            hidden_vector,
            ffn_weights_2,
            ffn_biases_2
        )

        # В logits находится по одной сырой оценке
        # для каждого слова словаря.
        logits = linear_layer(
            ffn_output,
            output_weights,
            output_biases
        )

        # Softmax превращает logits в карту вероятностей.
        probabilities = softmax(logits)

        hidden_before_relu.append(hidden_raw)
        hidden_vectors.append(hidden_vector)
        ffn_outputs.append(ffn_output)
        logits_by_position.append(logits)
        probabilities_by_position.append(probabilities)

    # Сохраняем промежуточные значения.
    # Они понадобятся обратному распространению ошибки.
    cache = {
        "input_tokens": input_tokens,
        "positioned_vectors": positioned_vectors,
        "queries": queries,
        "keys": keys,
        "values": values,
        "attention_weights": attention_weights_by_position,
        "context_vectors": context_vectors,
        "hidden_before_relu": hidden_before_relu,
        "hidden_vectors": hidden_vectors,
        "ffn_outputs": ffn_outputs,
        "logits": logits_by_position,
        "probabilities": probabilities_by_position,
    }

    return probabilities_by_position, cache


def linear_backward(
    input_vector,
    weights,
    output_gradient,
    weight_gradients,
    bias_gradients,
):
    """
    Передаёт градиент назад через линейный слой.

    Одновременно функция:
    - вычисляет градиент входного вектора;
    - накапливает градиенты весов;
    - накапливает градиенты смещений.
    """

    input_gradient = create_zero_vector(len(input_vector))

    # output_index — номер выходного нейрона.
    for output_index in range(len(weights)):
        # Это градиент ошибки для текущего выхода.
        current_output_gradient = output_gradient[output_index]

        # Градиент смещения равен градиенту выхода.
        bias_gradients[output_index] += current_output_gradient

        # input_index — номер входной координаты.
        for input_index in range(len(input_vector)):
            # Градиент веса равен:
            # градиент выхода × входное число.
            weight_gradients[output_index][input_index] += (
                current_output_gradient
                * input_vector[input_index]
            )

            # Передаём ошибку дальше назад, на вход слоя.
            input_gradient[input_index] += (
                current_output_gradient
                * weights[output_index][input_index]
            )

    return input_gradient


def create_layer_gradients(weights, biases):
    """Создаёт нулевые хранилища градиентов слоя."""

    weight_gradients = create_zero_matrix(
        len(weights),
        len(weights[0])
    )

    bias_gradients = create_zero_vector(len(biases))

    return weight_gradients, bias_gradients


def update_layer(
    weights,
    biases,
    weight_gradients,
    bias_gradients,
):
    """Обновляет веса слоя методом градиентного спуска."""

    for output_index in range(len(weights)):
        for input_index in range(len(weights[output_index])):
            weights[output_index][input_index] -= (
                LEARNING_RATE
                * weight_gradients[output_index][input_index]
            )

        biases[output_index] -= (
            LEARNING_RATE * bias_gradients[output_index]
        )


def train_step(input_tokens, target_tokens):
    """
    Выполняет один шаг обучения на одной последовательности.
    """

    # Сначала модель делает предсказания.
    probabilities_by_position, cache = forward(input_tokens)

    # Создаём нулевые градиенты для каждого обучаемого слоя.
    output_weight_gradients, output_bias_gradients = (
        create_layer_gradients(output_weights, output_biases)
    )

    ffn_weight_gradients_2, ffn_bias_gradients_2 = (
        create_layer_gradients(ffn_weights_2, ffn_biases_2)
    )

    ffn_weight_gradients_1, ffn_bias_gradients_1 = (
        create_layer_gradients(ffn_weights_1, ffn_biases_1)
    )

    query_weight_gradients, query_bias_gradients = (
        create_layer_gradients(query_weights, query_biases)
    )

    key_weight_gradients, key_bias_gradients = (
        create_layer_gradients(key_weights, key_biases)
    )

    value_weight_gradients, value_bias_gradients = (
        create_layer_gradients(value_weights, value_biases)
    )

    # Здесь накопятся градиенты обучаемых векторов слов.
    embedding_gradients = {}

    for word in vocabulary:
        embedding_gradients[word] = create_zero_vector(VECTOR_SIZE)

    context_gradients = []
    total_loss = 0.0
    sequence_length = len(input_tokens)

    # Сначала передаём ошибку назад через:
    # Softmax → выходной слой → FFN.
    for position in range(sequence_length):
        probabilities = probabilities_by_position[position]
        correct_word = target_tokens[position]
        correct_index = word_to_index[correct_word]

        # Cross-entropy: чем выше вероятность правильного
        # слова, тем меньше будет ошибка.
        correct_probability = probabilities[correct_index]
        total_loss += -math.log(
            max(correct_probability, 1e-12)
        )

        # Для связки Softmax + Cross-Entropy
        # градиент logits очень простой:
        # копируем вероятности и вычитаем 1
        # у правильного слова.
        logits_gradient = probabilities.copy()
        logits_gradient[correct_index] -= 1.0

        # Усредняем градиент по всем позициям.
        for index in range(len(logits_gradient)):
            logits_gradient[index] /= sequence_length

        # Выходной слой:
        # logits → градиент выхода FFN.
        ffn_output_gradient = linear_backward(
            cache["ffn_outputs"][position],
            output_weights,
            logits_gradient,
            output_weight_gradients,
            output_bias_gradients,
        )

        # Второй слой FFN:
        # выход FFN → градиент скрытого вектора.
        hidden_gradient = linear_backward(
            cache["hidden_vectors"][position],
            ffn_weights_2,
            ffn_output_gradient,
            ffn_weight_gradients_2,
            ffn_bias_gradients_2,
        )

        # Передаём градиент через ReLU.
        hidden_raw_gradient = []

        for hidden_index in range(HIDDEN_SIZE):
            if cache["hidden_before_relu"][position][hidden_index] > 0:
                hidden_raw_gradient.append(
                    hidden_gradient[hidden_index]
                )
            else:
                hidden_raw_gradient.append(0.0)

        # Первый слой FFN:
        # скрытый вектор → градиент контекстного вектора.
        context_gradient = linear_backward(
            cache["context_vectors"][position],
            ffn_weights_1,
            hidden_raw_gradient,
            ffn_weight_gradients_1,
            ffn_bias_gradients_1,
        )

        context_gradients.append(context_gradient)

    # Создаём градиенты Query, Key и Value
    # для каждой позиции текста.
    query_gradients = []
    key_gradients = []
    value_gradients = []

    for _ in range(sequence_length):
        query_gradients.append(
            create_zero_vector(VECTOR_SIZE)
        )
        key_gradients.append(
            create_zero_vector(VECTOR_SIZE)
        )
        value_gradients.append(
            create_zero_vector(VECTOR_SIZE)
        )

    scale = math.sqrt(VECTOR_SIZE)

    # Теперь передаём ошибку назад через Attention.
    for current_position in range(sequence_length):
        attention_weights = cache["attention_weights"][
            current_position
        ]

        context_gradient = context_gradients[current_position]
        attention_weight_gradients = []

        # context = сумма(importance × Value)
        for viewed_position in range(current_position + 1):
            importance = attention_weights[viewed_position]
            viewed_value = cache["values"][viewed_position]

            # Вычисляем, как ошибка зависит
            # от важности текущего Value.
            importance_gradient = dot_product(
                context_gradient,
                viewed_value
            )

            attention_weight_gradients.append(
                importance_gradient
            )

            # Вычисляем градиент самого Value.
            for coordinate in range(VECTOR_SIZE):
                value_gradients[viewed_position][coordinate] += (
                    importance
                    * context_gradient[coordinate]
                )

        # Обратный проход через Softmax.
        weighted_gradient_sum = 0.0

        for importance, importance_gradient in zip(
            attention_weights,
            attention_weight_gradients
        ):
            weighted_gradient_sum += (
                importance * importance_gradient
            )

        score_gradients = []

        for importance, importance_gradient in zip(
            attention_weights,
            attention_weight_gradients
        ):
            score_gradient = importance * (
                importance_gradient
                - weighted_gradient_sum
            )

            score_gradients.append(score_gradient)

        # score = dot(Query, Key) / sqrt(VECTOR_SIZE)
        # Поэтому ошибка score передаётся одновременно
        # в Query текущего слова и Key просматриваемого слова.
        for viewed_position in range(current_position + 1):
            score_gradient = score_gradients[viewed_position]

            current_query = cache["queries"][current_position]
            viewed_key = cache["keys"][viewed_position]

            for coordinate in range(VECTOR_SIZE):
                query_gradients[current_position][coordinate] += (
                    score_gradient
                    * viewed_key[coordinate]
                    / scale
                )

                key_gradients[viewed_position][coordinate] += (
                    score_gradient
                    * current_query[coordinate]
                    / scale
                )

    # Передаём градиенты Query, Key и Value
    # назад в исходные positioned_vectors.
    for position in range(sequence_length):
        query_input_gradient = linear_backward(
            cache["positioned_vectors"][position],
            query_weights,
            query_gradients[position],
            query_weight_gradients,
            query_bias_gradients,
        )

        key_input_gradient = linear_backward(
            cache["positioned_vectors"][position],
            key_weights,
            key_gradients[position],
            key_weight_gradients,
            key_bias_gradients,
        )

        value_input_gradient = linear_backward(
            cache["positioned_vectors"][position],
            value_weights,
            value_gradients[position],
            value_weight_gradients,
            value_bias_gradients,
        )

        word = input_tokens[position]

        # positioned_vector = embedding + position_vector.
        # Позиционный вектор фиксирован, поэтому обновляем
        # только обучаемый embedding слова.
        for coordinate in range(VECTOR_SIZE):
            embedding_gradients[word][coordinate] += (
                query_input_gradient[coordinate]
                + key_input_gradient[coordinate]
                + value_input_gradient[coordinate]
            )

    # После вычисления всех градиентов обновляем веса.
    update_layer(
        output_weights,
        output_biases,
        output_weight_gradients,
        output_bias_gradients,
    )

    update_layer(
        ffn_weights_2,
        ffn_biases_2,
        ffn_weight_gradients_2,
        ffn_bias_gradients_2,
    )

    update_layer(
        ffn_weights_1,
        ffn_biases_1,
        ffn_weight_gradients_1,
        ffn_bias_gradients_1,
    )

    update_layer(
        query_weights,
        query_biases,
        query_weight_gradients,
        query_bias_gradients,
    )

    update_layer(
        key_weights,
        key_biases,
        key_weight_gradients,
        key_bias_gradients,
    )

    update_layer(
        value_weights,
        value_biases,
        value_weight_gradients,
        value_bias_gradients,
    )

    # Обновляем обучаемые векторы слов.
    for word in vocabulary:
        for coordinate in range(VECTOR_SIZE):
            embeddings[word][coordinate] -= (
                LEARNING_RATE
                * embedding_gradients[word][coordinate]
            )

    # Возвращаем среднюю ошибку.
    return total_loss / sequence_length


def probability_map(prompt):
    """
    Возвращает отсортированную карту вероятностей
    следующего слова после prompt.
    """

    prompt_tokens = prompt.lower().split()

    # Проверяем, что модель знает все слова запроса.
    for word in prompt_tokens:
        if word not in embeddings:
            raise ValueError(
                f"Неизвестное модели слово: {word}"
            )

    probabilities_by_position, _ = forward(prompt_tokens)

    # Последняя позиция предсказывает следующее слово.
    next_word_probabilities = probabilities_by_position[-1]

    result = []

    for word, probability in zip(
        vocabulary,
        next_word_probabilities
    ):
        result.append((word, probability))

    # Ставим самые вероятные слова в начало.
    result.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return result


def print_probability_map(prompt):
    """Красиво печатает вероятности следующего слова."""

    print(f"\nЗапрос: {prompt!r}")

    for word, probability in probability_map(prompt):
        print(f"{word:>8}: {probability:.2%}")


def generate_text(prompt, max_new_tokens):
    """
    Продолжает текст по одному токену.

    На каждом шаге модель:
    1. получает весь уже написанный текст;
    2. вычисляет вероятности следующего слова;
    3. выбирает слово с самой большой вероятностью;
    4. добавляет его в конец текста.
    """

    # Превращаем начальный текст в список токенов.
    generated_tokens = prompt.lower().split()

    # Пустой запрос нельзя передать модели,
    # потому что ей нужна хотя бы одна позиция.
    if len(generated_tokens) == 0:
        raise ValueError("Начальный текст не может быть пустым")

    # Модель пока умеет работать только со словами,
    # которые находились в обучающем словаре.
    for word in generated_tokens:
        if word not in embeddings:
            raise ValueError(
                f"Неизвестное модели слово: {word}"
            )

    # Повторяем генерацию нужное количество раз.
    for _ in range(max_new_tokens):
        # Прогоняем весь накопленный текст через Transformer.
        probabilities_by_position, _ = forward(
            generated_tokens
        )

        # Последняя позиция содержит вероятности
        # следующего токена.
        next_word_probabilities = (
            probabilities_by_position[-1]
        )

        # Начинаем поиск самого вероятного токена
        # с первого элемента словаря.
        best_index = 0
        best_probability = next_word_probabilities[0]

        # Сравниваем вероятности остальных токенов.
        for index, probability in enumerate(
            next_word_probabilities
        ):
            if probability > best_probability:
                best_probability = probability
                best_index = index

        # Индекс с максимальной вероятностью
        # превращаем обратно в слово.
        next_word = vocabulary[best_index]

        # Добавляем выбранное слово в конец текста.
        generated_tokens.append(next_word)

    # Соединяем список токенов обратно в строку.
    return " ".join(generated_tokens)


print("Словарь:", vocabulary)

for sequence in training_sequences:
    # Все слова кроме последнего являются входами.
    training_inputs = sequence[:-1]

    # Все слова кроме первого являются таргетами.
    training_targets = sequence[1:]

    print("Входы:", training_inputs)
    print("Таргеты:", training_targets)


# До обучения вероятности почти случайные.
print_probability_map("кошка ест")


# Обучаем одновременно:
# embeddings, Query, Key, Value, FFN и выходной слой.
for epoch in range(EPOCHS):
    epoch_loss = 0.0

    # За одну эпоху проходим по всем учебным текстам.
    for sequence in training_sequences:
        training_inputs = sequence[:-1]
        training_targets = sequence[1:]

        epoch_loss += train_step(
            training_inputs,
            training_targets
        )

    # Получаем среднюю ошибку по учебным текстам.
    loss = epoch_loss / len(training_sequences)

    if epoch % 250 == 0:
        print(
            f"Эпоха {epoch:4d} | ошибка {loss:.6f}"
        )


# После обучения карта вероятностей должна измениться.
print_probability_map("кошка ест")
print_probability_map("собака ест")


# Генерируем по два новых слова.
# Модель должна дописать "ест корм" или "ест мясо".
print("\nГенерация:")
print(generate_text("кошка", max_new_tokens=2))
print(generate_text("собака", max_new_tokens=2))
