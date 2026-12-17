package Type;

public class TypeDemo {
    public static void main(String[] args) {
        System.out.println("========== Java 类型转换演示 ==========\n");

        demonstrateAutoConversion();
        demonstrateForcedConversion();
        demonstrateDataLoss();
        demonstratePrecisionLoss();

        System.out.println("\n========== 演示完成 ==========");
    }

    public static void demonstrateAutoConversion() {
        System.out.println("【一、自动类型转换（隐式转换）】");
        System.out.println("定义：小类型自动转换为大类型，不需要额外代码");
        System.out.println("转换方向：byte → short → int → long → float → double");
        System.out.println();

        byte byteNum = 10;
        short shortNum = byteNum;
        int intNum = shortNum;
        long longNum = intNum;
        float floatNum = longNum;
        double doubleNum = floatNum;

        System.out.println("示例：");
        System.out.println("  byte   → short: " + byteNum + " → " + shortNum);
        System.out.println("  short  → int:   " + shortNum + " → " + intNum);
        System.out.println("  int    → long:  " + intNum + " → " + longNum);
        System.out.println("  long   → float: " + longNum + " → " + floatNum);
        System.out.println("  float  → double:" + floatNum + " → " + doubleNum);

        System.out.println("\n特殊示例：char → int");
        char ch = 'A';
        int charToInt = ch;
        System.out.println("  char 'A' → int: " + ch + " → " + charToInt + " (ASCII码)");

        System.out.println("\n表达式中的自动类型转换：");
        int a = 10;
        double b = 5.5;
        double result = a + b;
        System.out.println("  int a = 10; double b = 5.5;");
        System.out.println("  a + b = " + result + " (int自动转为double)");
        System.out.println();
    }

    public static void demonstrateForcedConversion() {
        System.out.println("【二、强制类型转换（显式转换）】");
        System.out.println("定义：大类型强制转换为小类型，需要使用强制转换运算符");
        System.out.println("语法：目标类型 变量名 = (目标类型) 原始值;");
        System.out.println();

        double doubleNum = 100.99;
        float floatNum = (float) doubleNum;
        long longNum = (long) floatNum;
        int intNum = (int) longNum;
        short shortNum = (short) intNum;
        byte byteNum = (byte) shortNum;

        System.out.println("示例：");
        System.out.println("  double → float:  " + doubleNum + " → " + floatNum);
        System.out.println("  float  → long:   " + floatNum + " → " + longNum);
        System.out.println("  long   → int:    " + longNum + " → " + intNum);
        System.out.println("  int    → short:  " + intNum + " → " + shortNum);
        System.out.println("  short  → byte:   " + shortNum + " → " + byteNum);

        System.out.println("\n实际应用示例：");
        double pi = 3.14159265358979;
        int intPi = (int) pi;
        System.out.println("  double pi = " + pi);
        System.out.println("  int intPi = (int) pi; → " + intPi);
        System.out.println();
    }

    public static void demonstrateDataLoss() {
        System.out.println("【三、数据溢出问题】");
        System.out.println("警告：强制转换可能导致数据溢出！");
        System.out.println();

        int largeInt = 300;
        byte byteValue = (byte) largeInt;

        System.out.println("示例：");
        System.out.println("  int largeInt = 300;");
        System.out.println("  byte byteValue = (byte) largeInt;");
        System.out.println("  结果：" + largeInt + " → " + byteValue);
        System.out.println("  原因：byte范围是-128到127，300超出范围导致溢出");

        System.out.println("\n数据范围对比：");
        System.out.println("  byte:   " + Byte.MIN_VALUE + " 到 " + Byte.MAX_VALUE);
        System.out.println("  short:  " + Short.MIN_VALUE + " 到 " + Short.MAX_VALUE);
        System.out.println("  int:    " + Integer.MIN_VALUE + " 到 " + Integer.MAX_VALUE);
        System.out.println("  long:   " + Long.MIN_VALUE + " 到 " + Long.MAX_VALUE);
        System.out.println();
    }

    public static void demonstratePrecisionLoss() {
        System.out.println("【四、精度丢失问题】");
        System.out.println("警告：浮点数转整数会丢失小数部分！");
        System.out.println();

        double doubleValue = 123.456789;
        int intValue = (int) doubleValue;

        System.out.println("示例：");
        System.out.println("  double doubleValue = " + doubleValue + ";");
        System.out.println("  int intValue = (int) doubleValue;");
        System.out.println("  结果：" + doubleValue + " → " + intValue);
        System.out.println("  小数部分 .456789 被丢弃");

        System.out.println("\n精度对比：");
        float floatValue = 123.456789f;
        System.out.println("  double: " + doubleValue + " (15-17位有效数字)");
        System.out.println("  float:  " + floatValue + " (6-9位有效数字)");
        System.out.println("  int:    " + intValue + " (无小数部分)");
        System.out.println();
    }
}