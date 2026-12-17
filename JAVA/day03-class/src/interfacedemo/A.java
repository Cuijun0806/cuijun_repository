package interfacedemo;
//接口类:不能new对象，但可以作为引用创建子类对象
public interface A {
    //JDK8之前，接口中只能定义常量（public static final可以省略不写）和抽象方法（public abstract可以省略不写）
    //JDK8之后，接口中可以定义默认方法和静态方法
    void method();
    default void method2(){
        System.out.println("默认方法");
    }
    static void method3(){
        System.out.println("静态方法");
    }
}
