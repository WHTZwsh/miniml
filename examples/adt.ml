# 代数数据类型与模式匹配

type Option a = None | Some a;
type Tree a = Leaf | Node (Tree a) a (Tree a);

let map_opt = fn f -> fn o -> match o with | Some x -> Some (f x) | None -> None;
map_opt (fn n -> n + 1) (Some 41);
map_opt (fn n -> n + 1) None;

let rec insert = fn x -> fn t -> match t with | Leaf -> Node Leaf x Leaf | Node l v r -> if x < v then Node (insert x l) v r else if x > v then Node l v (insert x r) else t;
let rec to_list = fn t -> match t with | Leaf -> [] | Node l v r -> append (to_list l) (cons v (to_list r));

let t = insert 3 (insert 1 (insert 4 (insert 2 Leaf)));
to_list t;

type Shape = Circle int | Rect int int;
let area = fn s -> match s with | Circle r -> 3 * r * r | Rect w h -> w * h;
pair (area (Circle 2)) (area (Rect 3 4))
