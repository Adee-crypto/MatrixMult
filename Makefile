CC = gcc
CFLAGS = -I$(HOME)/.local/include
LDFLAGS = -L$(HOME)/.local/lib -lopenblas -lm

Lab6: matrix_multiplication.c
	$(CC) $(CFLAGS) -o Lab6 matrix_multiplication.c $(LDFLAGS)

run: Lab6
	./Lab6
