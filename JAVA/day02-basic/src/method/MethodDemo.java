package method;

public class MethodDemo {
    public static void main(String[] args) {
        //求和
        int a = 2;
        int b = 1;
        System.out.println("a+b=" + getSum(a, b));
        System.out.println("a+b=" + getSum(1.1, 1.2));
        //返回五个个四位数验证码
        for (int i = 1; i <= 5; i++) {
            System.out.println( "验证码" + i + "=" + getCode());
        }
    }

    public static int getSum(int a, int b) {
        return a + b;
//        System.out.println("a+b="+sum);
    }
    //重载getSum方法
    public static double getSum(double a, double b) {
        return a + b;
    }

    //返回一个四位数验证码
    public static int getCode() {
        double a = Math.random();
        int code = (int) (a * 9000 + 1000);
        return code;
    }
}