package DataType;

//演示Java的字面量
public class LiteralDemo {
    public static void printAllLiterals() {
        System.out.println("========== Java 字面量演示 ==========\n");

        System.out.println("1. 整数类型字面量：");
        int decimalLiteral = 100;
        int binaryLiteral = 0b1100100;
        int octalLiteral = 0144;
        int hexLiteral = 0x64;
        long longLiteral = 100L;
        System.out.println("   十进制: " + decimalLiteral);
        System.out.println("   二进制: " + binaryLiteral);
        System.out.println("   八进制: " + octalLiteral);
        System.out.println("   十六进制: " + hexLiteral);
        System.out.println("   长整型: " + longLiteral);

        System.out.println("\n2. 浮点类型字面量：");
        float floatLiteral = 3.14f;
        double doubleLiteral = 3.14159;
        double scientificNotation = 1.5e2;
        System.out.println("   float: " + floatLiteral);
        System.out.println("   double: " + doubleLiteral);
        System.out.println("   科学计数法: " + scientificNotation);

        System.out.println("\n3. 字符类型字面量：");
        char charLiteral = 'A';
        char unicodeLiteral = '\u0041';
        char escapeLiteral = '\n';
        System.out.println("   普通字符: " + charLiteral);
        System.out.println("   Unicode字符: " + unicodeLiteral);
        System.out.println("   转义字符: (换行符)");

        System.out.println("\n4. 字符串类型字面量：");
        String stringLiteral = "Hello, Java!";
        String multilineString = "\n第一行\n第二行\n第三行";
        System.out.println("   字符串: " + stringLiteral);
        System.out.println("   多行字符串: " + multilineString);

        System.out.println("\n5. 布尔类型字面量：");
        boolean trueLiteral = true;
        boolean falseLiteral = false;
        System.out.println("   true: " + trueLiteral);
        System.out.println("   false: " + falseLiteral);

        System.out.println("\n6. 空类型字面量：");
        String nullLiteral = null;
        System.out.println("   null: " + nullLiteral);

        System.out.println("\n========== 演示完成 ==========");
    }

    public static void main(String[] args) {
        printAllLiterals();
    }
}