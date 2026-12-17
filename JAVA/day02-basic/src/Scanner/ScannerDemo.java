package Scanner;

import java.util.Scanner;

public class ScannerDemo {
    public static void main(String[] args) {
        System.out.println("========== Java Scanner 输入输出演示 ==========\n");

        demonstrateBasicUsage();
        demonstrateDifferentTypes();
        demonstrateStringInput();
        demonstratePracticalExample();

        System.out.println("\n========== 演示完成 ==========");
    }

    public static void demonstrateBasicUsage() {
        System.out.println("【一、Scanner 基本使用】");
        System.out.println("Scanner 是 Java 提供的用于接收用户输入的类");
        System.out.println("使用步骤：");
        System.out.println("  1. 导入包：import java.util.Scanner;");
        System.out.println("  2. 创建对象：Scanner sc = new Scanner(System.in);");
        System.out.println("  3. 接收数据：类型 变量 = sc.nextXxx();");
        System.out.println("  4. 关闭对象：sc.close();");
        System.out.println();

        Scanner sc = new Scanner(System.in);

        System.out.print("请输入一个整数：");
        int num = sc.nextInt();
        System.out.println("您输入的整数是：" + num);

        System.out.println();
    }

    public static void demonstrateDifferentTypes() {
        System.out.println("【二、接收不同类型的数据】");
        System.out.println("Scanner 提供了多种方法接收不同类型的数据：");
        System.out.println("  - nextInt()：接收整数");
        System.out.println("  - nextDouble()：接收小数");
        System.out.println("  - nextBoolean()：接收布尔值");
        System.out.println("  - next()：接收字符串（遇空格结束）");
        System.out.println("  - nextLine()：接收整行字符串");
        System.out.println();

        Scanner sc = new Scanner(System.in);

        System.out.print("请输入一个小数：");
        double decimal = sc.nextDouble();
        System.out.println("您输入的小数是：" + decimal);

        System.out.print("请输入一个布尔值（true/false）：");
        boolean bool = sc.nextBoolean();
        System.out.println("您输入的布尔值是：" + bool);

        System.out.println();
    }

    public static void demonstrateStringInput() {
        System.out.println("【三、字符串输入的区别】");
        System.out.println("next() 和 nextLine() 的区别：");
        System.out.println("  - next()：遇到空格或回车就结束，不能接收空格后的内容");
        System.out.println("  - nextLine()：接收整行内容，包括空格");
        System.out.println();

        Scanner sc = new Scanner(System.in);

        System.out.print("请输入一个单词（使用next()接收）：");
        String word = sc.next();
        System.out.println("您输入的单词是：" + word);

        sc.nextLine();

        System.out.print("请输入一句话（使用nextLine()接收）：");
        String sentence = sc.nextLine();
        System.out.println("您输入的句子是：" + sentence);

        System.out.println();
    }

    public static void demonstratePracticalExample() {
        System.out.println("【四、实际应用示例】");
        System.out.println("模拟用户注册系统：");
        System.out.println();

        Scanner sc = new Scanner(System.in);

        System.out.println("=== 用户注册 ===");

        System.out.print("请输入用户名：");
        String username = sc.nextLine();

        System.out.print("请输入年龄：");
        int age = sc.nextInt();

        sc.nextLine();

        System.out.print("请输入邮箱：");
        String email = sc.nextLine();

        System.out.print("请输入余额：");
        double balance = sc.nextDouble();

        System.out.println("\n=== 注册成功 ===");
        System.out.println("用户名：" + username);
        System.out.println("年龄：" + age + " 岁");
        System.out.println("邮箱：" + email);
        System.out.println("余额：" + balance + " 元");

        sc.close();
    }
}