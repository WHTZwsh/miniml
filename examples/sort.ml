# 排序：插入排序与快速排序

let rec insert = fn x -> fn xs -> match xs with | [] -> [x] | h :: t -> if x <= h then cons x (cons h t) else cons h (insert x t);
let rec sort = fn xs -> match xs with | [] -> [] | h :: t -> insert h (sort t);

sort [5, 2, 9, 1, 5, 6];

let rec partition = fn p -> fn xs -> match xs with | [] -> ([], []) | h :: t -> match partition p t with | (lo, hi) -> if h < p then (cons h lo, hi) else (lo, cons h hi);
let rec qsort = fn xs -> match xs with | [] -> [] | p :: rest -> match partition p rest with | (lo, hi) -> append (qsort lo) (cons p (qsort hi));

qsort [5, 2, 9, 1, 5, 6];

let rec merge = fn a -> fn b -> match (a, b) with | ([], ys) -> ys | (xs, []) -> xs | (x :: xs, y :: ys) -> if x <= y then cons x (merge xs (cons y ys)) else cons y (merge (cons x xs) ys);
let rec split = fn xs -> match xs with | [] -> ([], []) | [x] -> ([x], []) | x :: y :: rest -> match split rest with | (a, b) -> (cons x a, cons y b);
let rec msort = fn xs -> match split xs with | ([], []) -> [] | ([x], []) -> [x] | (a, b) -> merge (msort a) (msort b);

msort [8, 3, 7, 4, 9, 2, 6, 5, 1]
