# 用 ADT 写一个表达式求值器

type Expr = Lit int | Add Expr Expr | Mul Expr Expr | Neg Expr | Var;

let rec eval = fn e -> fn x -> match e with | Lit n -> n | Add l r -> eval l x + eval r x | Mul l r -> eval l x * eval r x | Neg a -> neg (eval a x) | Var -> x;

let poly = Add (Mul (Lit 3) (Mul Var Var)) (Neg (Lit 8));
eval poly 5;

let rec size = fn e -> match e with | Lit n -> 1 | Add l r -> 1 + size l + size r | Mul l r -> 1 + size l + size r | Neg a -> 1 + size a | Var -> 1;
size poly;

let rec derive = fn e -> match e with | Lit n -> Lit 0 | Var -> Lit 1 | Add l r -> Add (derive l) (derive r) | Mul l r -> Add (Mul (derive l) r) (Mul l (derive r)) | Neg a -> Neg (derive a);
eval (derive poly) 5;
eval (derive (derive poly)) 5
