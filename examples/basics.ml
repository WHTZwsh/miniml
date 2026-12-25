# MiniML 基础：函数、多态、递归、列表

let id = fn x -> x;
let compose = fn f -> fn g -> fn x -> f (g x);
let twice = fn f -> fn x -> f (f x);

pair (id 1) (id true);
twice (fn n -> n * 2) 1;
compose (fn n -> n + 1) (fn n -> n * n) 5;

let rec map = fn f -> fn xs -> match xs with | [] -> [] | h :: t -> cons (f h) (map f t);
let rec filter = fn p -> fn xs -> match xs with | [] -> [] | h :: t -> if p h then cons h (filter p t) else filter p t;
let rec foldl = fn f -> fn acc -> fn xs -> match xs with | [] -> acc | h :: t -> foldl f (f acc h) t;

map (fn n -> n * n) [1, 2, 3, 4, 5];
filter (fn n -> n > 2) (map (fn n -> n * n) [1, 2, 3, 4]);
foldl (fn a -> fn b -> a + b) 0 [1, 2, 3, 4, 5];
let (a, b) = pair 10 20 in a + b
