# MiniML

一个用 **单个 Python 文件** 从零实现的函数式编程语言，无第三方依赖。

源码 → 词法分析 → 递归下降解析 → Hindley–Milner 类型推断 → 字节码编译 → 栈式虚拟机。
支持代数数据类型（ADT）、模式匹配、闭包（upvalue 捕获）、尾调用优化，自带反汇编器。

```
./miniml.py 或者 python3 miniml.py
```

## 特性一览

| 模块 | 内容 |
|---|---|
| 词法 / 语法 | 手写 Lexer（记录 `行:列` 位置）、递归下降 Parser、运算符优先级、行注释 `#` |
| 类型系统 | Hindley–Milner 推断：算法 W、unification、occurs check、let 多态、类型方案泛化与实例化、ADT 类型构造器 |
| 数据类型 | `int`、`bool`、元组、列表、用户自定义代数数据类型（可为递归、带类型参数） |
| 模式匹配 | 字面量、变量、通配符 `_`、元组、列表（`[]` / `::`）、构造器、嵌套模式、`when` 守卫 |
| 绑定 | `let`（含模式解构）、`let rec`、顶层持久定义、`fn` 参数解构 |
| 求值 | 编译为字节码，运行在带独立调用帧的栈式 VM 上；尾调用复用当前帧（TCO） |
| 闭包 | 词法作用域，按值捕获自由变量（upvalue 描述表由编译器静态解析） |
| 内置函数 | `pair fst snd cons head tail isnil nil length nth append range not neg abs mod min max` 与算术/比较运算符 |
| 调试 | `--disasm` 输出反汇编；`--test` 内置 147 项断言；`--demo` 交互演示；错误带源码位置 |

## 快速开始

```bash
python3 miniml.py                        # 交互式 REPL（环境跨行保持）
python3 miniml.py --demo                 # 演示
python3 miniml.py --test                 # 自检
python3 miniml.py examples/sort.ml       # 执行文件
python3 miniml.py --disasm examples/eval.ml  # 执行并打印字节码
```

REPL 中多条语句用 `;` 分隔，顶层 `let name = expr` 会持久化到环境中：

```
>>> type Option a = None | Some a;
type Option a = None | Some a
>>> let map_opt = fn f -> fn o -> match o with | Some x -> Some (f x) | None -> None;
val map_opt : ('a -> 'b) -> Option 'a -> Option 'b = <fun>
>>> map_opt (fn n -> n * 2) (Some 21)
val it : Option int = Some 42
```

## 语言示例

### 函数与多态

```ml
let id = fn x -> x;
let compose = fn f -> fn g -> fn x -> f (g x);
pair (id 1) (id true)
```

```
val id : 'a -> 'a = <fun>
val compose : ('a -> 'b) -> ('c -> 'a) -> 'c -> 'b = <fun>
val it : (int, bool) = (1, true)
```

### 列表、模式匹配与守卫

```ml
let rec sum = fn xs -> match xs with | [] -> 0 | x :: xs -> x + sum xs;
let rec filter = fn p -> fn xs -> match xs with | [] -> [] | h :: t -> if p h then cons h (filter p t) else filter p t;
filter (fn n -> n > 2) [3, 1, 5]
```

```
val sum : [int] -> int = <fun>
val filter : ('a -> bool) -> ['a] -> ['a] = <fun>
val it : [int] = [3, 5]
```

守卫可以引用模式绑定的变量：

```ml
match 7 with | x when x < 5 -> 1 | x when x < 10 -> 2 | _ -> 3
```

### 代数数据类型

```ml
type Option a = None | Some a;
type Tree a = Leaf | Node (Tree a) a (Tree a);

let rec insert = fn x -> fn t -> match t with | Leaf -> Node Leaf x Leaf | Node l v r -> if x < v then Node (insert x l) v r else if x > v then Node l v (insert x r) else t;
let rec to_list = fn t -> match t with | Leaf -> [] | Node l v r -> append (to_list l) (cons v (to_list r));
to_list (insert 3 (insert 1 (insert 2 (insert 4 Leaf))))
```

```
type Option a = None | Some a
type Tree a = Leaf | Node (Tree a) a (Tree a)
val insert : int -> Tree int -> Tree int = <fun>
val to_list : Tree 'a -> ['a] = <fun>
val it : [int] = [1, 2, 3, 4]
```

### 解构绑定

```ml
let (a, b) = pair 1 true in pair b a;
(fn (x, y) -> x * y) (6, 7);
let [p, q] = [10, 20] in p + q
```

### 类型错误与运行时错误

```
>>> fn x -> x x
!! type error at 1:9: infinite type: 'a occurs in 'a -> 'b

>>> match 1 with | true -> 0
!! type error at 1:16: cannot unify int with bool

>>> match 3 with | 1 -> 0
!! runtime error at 1:1: non-exhaustive match
```

## 字节码与虚拟机

编译结果是一段 `Code`（指令数组、常量池、指令-源码位置表、局部槽位数、upvalue 名表）。
`.class` 式的嵌套闭包代码作为常量嵌入常量池。

```
$ python3 miniml.py --disasm  (截取自 let rec len = fn xs -> match xs with | [] -> 0 | _ :: t -> 1 + len t)
code <module> (arity=0, locals=0, upvalues=0)
   0  MAKE_CLOSURE  0 ()
   1  RETURN
  code <fn> (arity=1, locals=5, upvalues=0)
     0  LOAD_LOCAL    0
     1  STORE_LOCAL   1
     2  LOAD_LOCAL    1
     3  LIST_EMPTY
     4  JUMP_IF_FALSE 7
     5  CONST         0
     6  RETURN
     7  LOAD_LOCAL    1
     8  LIST_EMPTY
     9  JUMP_IF_TRUE  24
    10  LOAD_LOCAL    1
    11  LIST_HEAD
    12  STORE_LOCAL   2
    13  LOAD_LOCAL    1
    14  LIST_TAIL
    15  STORE_LOCAL   3
    16  LOAD_LOCAL    3
    17  STORE_LOCAL   4
    18  CONST         1
    19  LOAD_GLOBAL   len
    20  LOAD_LOCAL    4
    21  CALL
    22  BINOP         +
    23  RETURN
    24  FAIL          non-exhaustive match
```

### 指令集（24 条）

| 类别 | 指令 |
|---|---|
| 栈 / 常量 | `CONST` `POP` `DUP` |
| 变量 | `LOAD_LOCAL` `STORE_LOCAL` `LOAD_UPVAL` `LOAD_GLOBAL` |
| 控制流 | `JUMP` `JUMP_IF_FALSE` `JUMP_IF_TRUE` `CALL` `TAILCALL` `RETURN` `FAIL` |
| 函数 | `MAKE_CLOSURE` |
| 数据 | `MAKE_TUPLE` `MAKE_LIST` `GET_FIELD` `LIST_EMPTY` `LIST_HEAD` `LIST_TAIL` `MAKE_CON` `IS_CON` |
| 运算 | `BINOP` |

## 实现要点

### Hindley–Milner 类型推断

- 类型用可变 `TVar` 链做 unification，`prune` 走拜访问题链；`occurs` 检查防止无限类型。
- `let` 通过 `generalize(env, t)` 泛化未被环境约束的自由变量；每次引用 `instantiate` 生成新鲜变量，因此 `let id = fn x -> x in pair (id 1) (id true)` 能推断成 `(int, bool)`。
- 类型构造器 `TData(name, args)` 支持参数化 ADT；声明时构造器被翻译成类型方案，如 `Some : ∀a. a -> Option a`、`Nil : ∀a. List a`。
- 模式类型检查逐层约束模式与匹配对象：列表模式会统一 `[a]`，构造器模式按方案解构参数类型，并检查参数个数与重复绑定。

### 模式匹配的编译

每个分支编译成「测试 + 绑定」：都把待匹配值先存进局部槽位，测试失败就跳到下一分支起点。
- `PatInt` / `PatBool`：`LOAD + CONST + BINOP == + JUMP_IF_FALSE`
- `PatTuple` / `PatCon`：`GET_FIELD i` 取字段送给子模式；构造器先 `IS_CON name` 判定
- `PatCons`：`LIST_EMPTY` 反判、`LIST_HEAD` / `LIST_TAIL` 拆出子模式；空列表同理用 `LIST_EMPTY`
- 全部失败后落入 `FAIL "non-exhaustive match"`；`when` 守卫失败同样跳到下一分支

### 闭包与 upvalue

编译器为每个函数维护作用域栈与局部槽位表。子函数解析自由变量时沿父编译器链查找：
父级局部 → 源 `(0, slot)`；父级 upvalue → `(1, idx)`。
`MAKE_CLOSURE` 在运行时按源描述从当前帧取出值，组成子闭包自己的 upvalue 数组。
`let rec f = fn ...` 特殊在子闭包的自引用被编译成 `self` 源 `(2, 0)`，闭包创建后回填自己，实现局部递归。

### 尾调用

`TAILCALL` 如果命中闭包，**不新增帧**：直接改写当前帧的 `code / ip / locals / upvalues`。
`CALL` 才压入新帧。因此 `let rec sum = fn n -> fn acc -> if n == 0 then acc else sum (n - 1) (acc + n) in sum 100000 0` 只需恒定栈空间。
非尾递归在 VM 里也只是帧数组增长，不消耗 Python 调用栈。

## 项目结构

```
miniml.py       全部实现（词法 / 解析 / 类型系统 / 编译器 / VM / 驱动）
examples/
  basics.ml     基础函数、多态、列表高阶函数
  adt.ml        Option / Tree / Shape 代数数据类型
  sort.ml       插入排序、快速排序、归并排序
  eval.ml       用 ADT 实现的表达式求值 + 求导
```

## 已知限制

- 不支持相互递归（`let rec ... and ...`）；`let rec` 右侧必须是 `fn` 表达式。
- `==` / `!=` / 比较只对 `int` 有定义；无字符串、浮点数。
- 模式匹配不做静态穷尽性检查，靠运行时 `non-exhaustive match` 报错。
- 构造器名首字母必须大写，以便与模式变量区分；`fn` 参数中的构造器模式需要括号。
- 没有模块系统 / IO；列表 `tail` 会复制切片（纯函数语义，非性能优化目标）。

## License

Apache-2.0，见 [LICENSE](LICENSE)。
