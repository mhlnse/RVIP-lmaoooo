#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include <time.h>
#define N 1000

typedef struct { //структура элемента 
    float v; //осн значение
    float dv; //дельта
} elem;
 
//глоабльные массивы, используем такие, тк очень крупные
elem V[N][N], R[N][N]; //входные данные
float Spp[N][N]; //результат преобразований(S'')
float row_max[N]; //max(Sij) для строки
int Y[N]; // индексы строк
int Y_count = 0;

//обмен строк a и b
void swap_rows(int a, int b) {
    for (int j = 0; j < N; j++) {
        float t = Spp[a][j]; //тут меняем местами a и b
        Spp[a][j] = Spp[b][j];
        Spp[b][j] = t;
    }
    float tm = row_max[a]; //меняем местами их максимумы
    row_max[a] = row_max[b];
    row_max[b] = tm;

    int ti = Y[a]; //меняем индексы строк в Y чтобы данные не крашились
    Y[a] = Y[b];
    Y[b] = ti;
}

//быстрая сортировка тут
void quicksort(int l, int r) {
    int i = l, j = r;
    float p = row_max[(l + r) / 2]; //опорный эл-т посередине

    while (i <= j) {
        while (row_max[i] > p) i++;
        while (row_max[j] < p) j--;
        if (i <= j) { //если указатели пересеклись, меняем строки и сдвигаем указатели
            swap_rows(i, j);
            i++; j--;
        }
    }
    if (l < j) quicksort(l, j); 
    if (i < r) quicksort(i, r);
}

//ф-ция сохранения матриц в отдельные файлы
void save_VR() {
    FILE *fv = fopen("V.txt", "w"); //открываем файл д/записи, w – для записи
    FILE *fr = fopen("R.txt", "w");

    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            fprintf(fv, "%f %f\n", V[i][j].v, V[i][j].dv); //запись данных
            fprintf(fr, "%f %f\n", R[i][j].v, R[i][j].dv);
        }

    fclose(fv); //закрываем файлы обязательно
    fclose(fr);
}

void save_Spp() {
    FILE *fs = fopen("Spp.txt", "w");
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++)
            fprintf(fs, "%f ", Spp[i][j]);
        fprintf(fs, "\n");
    }
    fclose(fs);
}

void save_Y() {
    FILE *fy = fopen("Ypp.txt", "w");
    for (int i = 0; i < Y_count; i++)
        fprintf(fy, "%d\n", Y[i]);
    fclose(fy);
}

void compute_Spp_Y() { //ф-ция вычисления S'', Y'' выделена для переиспользования
    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        float maxv = 0.0f;
        int has_pos = 0;
        for (int j = 0; j < N; j++) {
            float S  = R[i][j].v  - V[i][j].v;
            float dS = R[i][j].dv - V[i][j].dv;
            float Sp = (S - dS >= 0) ? 0.0f : dS;
            Spp[i][j] = fabsf(Sp);
            if (Spp[i][j] > 0) has_pos = 1;
            if (Spp[i][j] > maxv) maxv = Spp[i][j];
        }
        row_max[i] = maxv;
        Y[i] = has_pos ? i : -1;
    }

    //формируем Y с реальными индексами
    Y_count = 0; //обнуление перед формированием
    for (int i = 0; i < N; i++)
        if (Y[i] != -1)
            Y[Y_count++] = i;
}

int main() {
    srand(time(NULL));

    //таймеры
    double T_gen, T_calc, T_total;
    double t1, t2;

    t1 = omp_get_wtime();

    //генерация V, R
    double t_gen_start = omp_get_wtime(); //сохр время начала генерации

    #pragma omp parallel for collapse(2) //создаёи параллельные потоки
    for (int i = 0; i < N; i++) //создаём случайнве числа для матриц
        for (int j = 0; j < N; j++) {
            V[i][j].v  = 1 + rand() % 100;
            V[i][j].dv = (float)rand() / RAND_MAX;

            R[i][j].v  = 1 + rand() % 100;
            R[i][j].dv = (float)rand() / RAND_MAX;
        }

    double t_gen_end = omp_get_wtime();
    T_gen = t_gen_end - t_gen_start; //считаем время генерации

    //измеряем T1 с 1 потоком
    int original_threads = omp_get_max_threads(); //сохр оригинальное число потоков
    omp_set_num_threads(1); //один поток
    double t1_start = omp_get_wtime();
    compute_Spp_Y(); //ычисление S'' и Y
    double t1_end = omp_get_wtime();
    double T1 = t1_end - t1_start; //время 1 потока

    //измеряем Ta с оригинальным числом потоков
    omp_set_num_threads(original_threads); //восстановили число потоков
    double t2_start = omp_get_wtime();
    compute_Spp_Y(); //вычисление S'' и Y параллельно
    double t2_end = omp_get_wtime();
    double Ta = t2_end - t2_start; //время p потоков

    T_calc = Ta; //время вычислений для t_crit


    //сорт
    quicksort(0, N - 1);

    //сейв
    save_VR();
    save_Spp();
    save_Y();

    t2 = omp_get_wtime();
    T_total = t2 - t1;

    //расчёты наши тут
    int p = omp_get_max_threads();
    double Sn = T1 / Ta;
    double f = 0.95;//это доля параллельной части
    double Sn_max = 1.0 / (1.0 - f);//по амдалу считаем (там формула smax = 1/(1-f) )

    double t_crit = T_calc;

    printf("Потоков OpenMP: %d\n", p);
    printf("Время генерации матриц V и R: %lf sec\n", T_gen);
    printf("Время вычисления S, S’, S’’ и массива Y: %lf sec\n", T_calc);
    printf("Полное время выполнения программы: %lf sec\n", Ta);
    printf("Ускорение: %lf\n", Sn);
    printf("Максимальное ускорение: %lf\n", Sn_max);
    printf("Минимальное критическое время (t_crit): %lf sec\n", t_crit);
    printf("Количество строк с положительными элементами (Y size): %d\n", Y_count);

    return 0;
}