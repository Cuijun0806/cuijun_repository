package IfSwitch;

import java.util.Scanner;

public class ifswitch {
    public static void main(String[] args) {
        System.out.println("========== Java 分支结构和循环结构演示 ==========\n");

        demonstrateBranchStructure();
        demonstrateLoopStructure();
        demonstrateLoopControl();

        System.out.println("\n========== 演示完成 ==========");

    }

    public static void demonstrateBranchStructure() {
        System.out.println("【一、分支结构】");
        System.out.println();

        demonstrateIfStatement();
        demonstrateIfElseStatement();
        demonstrateIfElseIfElseStatement();
        demonstrateSwitchStatement();
    }

    public static void demonstrateIfStatement() {
        System.out.println("1. if 语句（单分支）");
        System.out.println("语法：if (条件) { 执行语句; }");
        System.out.println("特点：条件为true时执行，false时跳过");
        System.out.println();

        int age = 18;
        System.out.println("示例：判断是否成年");
        System.out.println("int age = " + age + ";");
        System.out.println("if (age >= 18) { System.out.println(\"已成年\"); }");

        if (age >= 18) {
            System.out.println("结果：已成年");
        }

        System.out.println("\n简化写法（只有一条语句时，大括号可省略）：");
        System.out.println("if (age >= 18) System.out.println(\"已成年\");");
        System.out.println();
    }

    public static void demonstrateIfElseStatement() {
        System.out.println("2. if-else 语句（双分支）");
        System.out.println("语法：if (条件) { 语句1; } else { 语句2; }");
        System.out.println("特点：条件为true执行语句1，false执行语句2");
        System.out.println();

        int score = 55;
        System.out.println("示例：判断是否及格");
        System.out.println("int score = " + score + ";");
        System.out.println("if (score >= 60) { System.out.println(\"及格\"); }");
        System.out.println("else { System.out.println(\"不及格\"); }");

        if (score >= 60) {
            System.out.println("结果：及格");
        } else {
            System.out.println("结果：不及格");
        }

        System.out.println();
    }

    public static void demonstrateIfElseIfElseStatement() {
        System.out.println("3. if-else if-else 语句（多分支）");
        System.out.println("语法：if (条件1) { 语句1; } else if (条件2) { 语句2; } else { 语句3; }");
        System.out.println("特点：从上到下判断，满足一个条件后不再执行其他分支");
        System.out.println();

        int score = 85;
        System.out.println("示例：成绩等级判定");
        System.out.println("int score = " + score + ";");

        if (score >= 90) {
            System.out.println("结果：优秀");
        } else if (score >= 80) {
            System.out.println("结果：良好");
        } else if (score >= 70) {
            System.out.println("结果：中等");
        } else if (score >= 60) {
            System.out.println("结果：及格");
        } else {
            System.out.println("结果：不及格");
        }

        System.out.println();
    }

    public static void demonstrateSwitchStatement() {
        System.out.println("4. switch 语句（多分支选择）");
        System.out.println("语法：");
        System.out.println("switch (表达式) {");
        System.out.println("    case 值1: 语句1; break;");
        System.out.println("    case 值2: 语句2; break;");
        System.out.println("    default: 默认语句;");
        System.out.println("}");
        System.out.println("特点：");
        System.out.println("  - 表达式类型：byte, short, int, char, String, 枚举");
        System.out.println("  - case后面的值必须是常量");
        System.out.println("  - break防止case穿透");
        System.out.println();

        int day = 3;
        System.out.println("示例：星期几判定");
        System.out.println("int day = " + day + ";");

        switch (day) {
            case 1:
                System.out.println("结果：星期一");
                break;
            case 2:
                System.out.println("结果：星期二");
                break;
            case 3:
                System.out.println("结果：星期三");
                break;
            case 4:
                System.out.println("结果：星期四");
                break;
            case 5:
                System.out.println("结果：星期五");
                break;
            case 6:
                System.out.println("结果：星期六");
                break;
            case 7:
                System.out.println("结果：星期日");
                break;
            default:
                System.out.println("结果：输入错误");
        }

        System.out.println("\n示例2：case穿透现象（不写break）");
        int month = 3;
        System.out.println("int month = " + month + ";");

        switch (month) {
            case 1:
            case 2:
            case 3:
                System.out.println("结果：第一季度");
                break;
            case 4:
            case 5:
            case 6:
                System.out.println("结果：第二季度");
                break;
            default:
                System.out.println("结果：其他季度");
        }

        System.out.println();
    }

    public static void demonstrateLoopStructure() {
        System.out.println("【二、循环结构】");
        System.out.println();

        demonstrateForLoop();
        demonstrateWhileLoop();
        demonstrateDoWhileLoop();
        demonstrateEnhancedForLoop();
    }

    public static void demonstrateForLoop() {
        System.out.println("1. for 循环");
        System.out.println("语法：for (初始化; 条件; 迭代) { 循环体; }");
        System.out.println("特点：");
        System.out.println("  - 适合已知循环次数的情况");
        System.out.println("  - 初始化只执行一次");
        System.out.println("  - 条件为true时继续循环");
        System.out.println();

        System.out.println("示例1：打印1到5");
        System.out.println("for (int i = 1; i <= 5; i++) { System.out.println(i); }");
        for (int i = 1; i <= 5; i++) {
            System.out.println("  i = " + i);
        }

        System.out.println("\n示例2：计算1到100的和");
        int sum = 0;
        for (int i = 1; i <= 100; i++) {
            sum += i;
        }
        System.out.println("1到100的和 = " + sum);

        System.out.println("\n示例3：嵌套循环（打印九九乘法表前3行）");
        for (int i = 1; i <= 3; i++) {
            for (int j = 1; j <= i; j++) {
                System.out.print(j + "×" + i + "=" + (i * j) + "\t");
            }
            System.out.println();
        }

        System.out.println();
    }

    public static void demonstrateWhileLoop() {
        System.out.println("2. while 循环");
        System.out.println("语法：while (条件) { 循环体; }");
        System.out.println("特点：");
        System.out.println("  - 先判断后执行");
        System.out.println("  - 条件为false时循环结束");
        System.out.println("  - 适合未知循环次数的情况");
        System.out.println();

        System.out.println("示例：计算1到100的和");
        int sum = 0;
        int i = 1;
        while (i <= 100) {
            sum += i;
            i++;
        }
        System.out.println("1到100的和 = " + sum);

        System.out.println("\n示例：猜数字游戏");
        int target = 50;
        int guess = 0;
        int count = 0;

        System.out.println("目标数字：" + target);
        System.out.println("模拟猜测过程：");

        while (guess != target) {
            count++;
            guess = (int) (Math.random() * 100);
            System.out.println("第" + count + "次猜测：" + guess);
            if (guess < target) {
                System.out.println("  太小了");
            } else if (guess > target) {
                System.out.println("  太大了");
            }
        }
        System.out.println("恭喜！猜对了！共猜了" + count + "次");

        System.out.println();
    }

    public static void demonstrateDoWhileLoop() {
        System.out.println("3. do-while 循环");
        System.out.println("语法：do { 循环体; } while (条件);");
        System.out.println("特点：");
        System.out.println("  - 先执行后判断");
        System.out.println("  - 至少执行一次循环体");
        System.out.println("  - 适合需要先执行一次的情况");
        System.out.println();

        System.out.println("示例：菜单选择");
        Scanner sc = new Scanner(System.in);
        int choice;

        System.out.println("模拟菜单选择：");
        System.out.println("1. 查询余额");
        System.out.println("2. 存款");
        System.out.println("3. 取款");
        System.out.println("4. 退出");

        do {
            System.out.print("\n请选择操作（1-4）：");
            choice = (int) (Math.random() * 4) + 1;
            System.out.println(choice);

            switch (choice) {
                case 1:
                    System.out.println("执行：查询余额");
                    break;
                case 2:
                    System.out.println("执行：存款");
                    break;
                case 3:
                    System.out.println("执行：取款");
                    break;
                case 4:
                    System.out.println("执行：退出系统");
                    break;
            }
        } while (choice != 4);

        System.out.println("\n对比：while循环可能一次都不执行");
        int num = 10;
        System.out.println("int num = " + num + ";");
        System.out.println("while (num < 5) { ... }");
        while (num < 5) {
            System.out.println("这行不会执行");
            num++;
        }
        System.out.println("while循环结束，num = " + num);

        System.out.println("\ndo-while循环至少执行一次");
        num = 10;
        System.out.println("int num = " + num + ";");
        System.out.println("do { ... } while (num < 5);");
        do {
            System.out.println("这行会执行一次");
            num++;
        } while (num < 5);
        System.out.println("do-while循环结束，num = " + num);

        System.out.println();
    }

    public static void demonstrateEnhancedForLoop() {
        System.out.println("4. 增强for循环（for-each）");
        System.out.println("语法：for (元素类型 变量 : 数组/集合) { 循环体; }");
        System.out.println("特点：");
        System.out.println("  - 用于遍历数组或集合");
        System.out.println("  - 语法简洁，不需要索引");
        System.out.println("  - 只能读取，不能修改数组元素");
        System.out.println();

        System.out.println("示例1：遍历数组");
        int[] numbers = {1, 2, 3, 4, 5};
        System.out.println("int[] numbers = {1, 2, 3, 4, 5};");
        System.out.println("for (int num : numbers) { System.out.println(num); }");
        for (int num : numbers) {
            System.out.println("  " + num);
        }

        System.out.println("\n示例2：遍历字符串数组");
        String[] fruits = {"苹果", "香蕉", "橙子"};
        System.out.println("String[] fruits = {\"苹果\", \"香蕉\", \"橙子\"};");
        System.out.println("for (String fruit : fruits) { System.out.println(fruit); }");
        for (String fruit : fruits) {
            System.out.println("  " + fruit);
        }

        System.out.println();
    }

    public static void demonstrateLoopControl() {
        System.out.println("【三、循环控制语句】");
        System.out.println();

        demonstrateBreak();
        demonstrateContinue();
        demonstrateReturn();
    }

    public static void demonstrateBreak() {
        System.out.println("1. break 语句");
        System.out.println("作用：跳出当前循环（结束循环）");
        System.out.println();

        System.out.println("示例1：找到第一个能被7整除的数");
        for (int i = 1; i <= 20; i++) {
            if (i % 7 == 0) {
                System.out.println("找到：" + i);
                break;
            }
        }

        System.out.println("\n示例2：嵌套循环中的break");
        System.out.println("break只跳出当前循环，不影响外层循环");
        outer:
        for (int i = 1; i <= 3; i++) {
            for (int j = 1; j <= 3; j++) {
                System.out.println("i=" + i + ", j=" + j);
                if (i == 2 && j == 2) {
                    System.out.println("break跳出内层循环");
                    break;
                }
            }
        }

        System.out.println("\n示例3：带标签的break（跳出多层循环）");
        outer:
        for (int i = 1; i <= 3; i++) {
            for (int j = 1; j <= 3; j++) {
                System.out.println("i=" + i + ", j=" + j);
                if (i == 2 && j == 2) {
                    System.out.println("break outer跳出所有循环");
                    break outer;
                }
            }
        }

        System.out.println();
    }

    public static void demonstrateContinue() {
        System.out.println("2. continue 语句");
        System.out.println("作用：跳过本次循环，继续下一次循环");
        System.out.println();

        System.out.println("示例：打印1到10中的奇数");
        for (int i = 1; i <= 10; i++) {
            if (i % 2 == 0) {
                continue;
            }
            System.out.println("  " + i);
        }

        System.out.println("\n示例：跳过特定元素");
        int[] numbers = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        System.out.println("跳过能被3整除的数：");
        for (int num : numbers) {
            if (num % 3 == 0) {
                continue;
            }
            System.out.println("  " + num);
        }

        System.out.println();
    }

    public static void demonstrateReturn() {
        System.out.println("3. return 语句");
        System.out.println("作用：结束方法，返回到调用者");
        System.out.println("注意：return会直接结束整个方法，不仅仅是循环");
        System.out.println();

        System.out.println("示例：查找数组中的特定元素");
        int[] numbers = {1, 3, 5, 7, 9};
        int target = 5;
        System.out.println("查找数字 " + target + " 在数组中的位置");

        int index = findElement(numbers, target);
        if (index != -1) {
            System.out.println("找到元素 " + target + "，索引为 " + index);
        } else {
            System.out.println("未找到元素 " + target);
        }

        System.out.println();
    }

    public static int findElement(int[] arr, int target) {
        for (int i = 0; i < arr.length; i++) {
            if (arr[i] == target) {
                return i;
            }
        }
        return -1;
    }
}